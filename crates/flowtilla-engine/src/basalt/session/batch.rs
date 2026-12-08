//! The batch session core, part A: the held prompt through the solo run (P1417-1582) (design
//! `logs/briefs/DESIGN-session-core.md`, "admit.rs"; this lane names it `batch.rs`, with the
//! solo run in `batch_solo.rs`).
//!
//! [`BatchCore::start`] is `_hold_prompt` (P1883-1898): the prompt goes to the engine once, as
//! `PROMPT <bytes><header_words>` + body for a text prompt or `PROMPTI[ img] <ids>` for ids,
//! and the core waits for the reply.  A text prompt's `settle` clamp of `max_new`
//! (prompt.py:100-112, P1433) is the glue's tokenizer business: the core assumes ids, or a
//! `max_new` the glue already settled.  Then come the control lines through the board's
//! fairness (`enter_waiting`/`try_take`, P1345-1387), the `attach` PMATCH (P1452-1460) and the
//! alone decision (P1491-1508); the solo run proper, its BYIELD rule and the after-DONE
//! housekeeping are in [`batch_solo`](super::batch_solo).  Continuing in a slot (P1584+) is
//! part B: run 5a ports its slot wait, P1586-1630 ([`batch_admit`](super::batch_admit)); the
//! admission send and the request that already has a slot (P1631-1658, P1659+) are run 5b's
//! and end the session naming it, with the `finally` housekeeping (P1826-1867, P1436-1441)
//! every end after a hold gets anyway.
//!
//! Every suspension of the Python generator is a state here: each `yield from
//! self._take_control`, `_control` loop and `_hold_prompt` reply wait resumes on the [`Input`]
//! Python would have been woken by.  Python's locals are the core's fields (`out`, `pending`,
//! `left`, `extra`, `meet`, `epoch`, the handle, `holding`, `solo_slot`, `reserved`, `run0`,
//! `run_size`, `yields`, `yielded`, and `carry`/`first`/`last0`/`read_ms` through the
//! [`Tally`]); run 5a's slot wait adds its locals `ticket`, `place`, the claimed `slot`
//! (`admit_slot`) and the `attach` reply's routing [`AttachBack`].  Part B's rest (its generation,
//! `gen0`, `solo_again`, `stop_sent`) arrive with the code that reads them, an unused
//! private field being a build error this crate may not `#[allow]`.  The engine generation
//! (`born`, `held["gen"]`) is not modelled: a restart is LA4's glue, which ends or restarts
//! the core instead — so the `finally`'s `gen == born` releases always hold, a `PFREE` is due
//! after a successful hold on a live engine, and the drain's `born` guard is EOF-only.

use std::time::Duration;

use super::super::wire::{split_err, Command, EngineLine as L, Logprobs, REQUEST_ERRS};
use super::allow::HEARTBEAT_S;
use super::batch_admit::SLOT_WAIT_S;
use super::ctl::{CtlRun, PollEvents, LOST_STEP};
use super::drain::DrainCtl;
use super::err_kind::request_or_engine;
use super::tally::Tally;
use super::{
    Core, End, EngineFacts, Input as I, Now, Output, Prompt, SessionError, SessionSpec, SlotBoard, WaitTicket,
};

/// The held prompt said nothing for `silence_s`: `_hold_prompt`'s `_batch_timeout`
/// (P1905-1906) with the `; the server ended the engine` suffix (P1068).
const PROMPT_SILENT: &str = "the engine did not answer the held prompt; the server ended the engine";

/// The `_generate_batched` states of part A (design "Batch states"; the rest are run 5's).
#[derive(Clone, Debug)]
pub(super) enum BatchState {
    /// `_hold_prompt` (P1883-1898) is in flight: waiting for the `PROMPT <handle> <n>` reply,
    /// the silence window running from `since` (P1902-1907).
    Holding {
        since: Now,
    },
    /// `_take_control` (P1345-1387): waiting for the control lines.
    WaitCtl {
        ticket: WaitTicket,
        /// Part B's re-asks pass the `ctl_epoch` they left at (P1652); the first take has none.
        after_epoch: Option<i64>,
        /// The 10 s heartbeat of `_take_control` (P1354, 1383-1385).
        beat: Now,
    },
    /// `attach`/`_meet` (P1452-1460, P1910-1938): the `PMATCH` went out and its reply is
    /// drained; `snap_epoch` is the `snap` the reply records as `epoch` (P1456-1458).
    Matching {
        drain: DrainCtl,
        snap_epoch: Vec<i64>,
    },
    /// The solo run: the [`CtlRun`] lives in [`BatchCore::ctl`] so one step can split-borrow
    /// it against the tally and the core.
    SoloRun,
    /// The slot wait of part B (P1586-1630, `batch_admit`): the top of Python's `while True`,
    /// turned once per entry and never suspended mid-turn.
    AdmitTop,
    /// `self.slot_cv.wait(timeout=10.0)` for a free slot (P1622): a board change or the cap
    /// `beat + SLOT_WAIT_S` wakes the loop top.
    AdmitWait {
        beat: Now,
    },
    /// The consumer-left `finally` (P1845-1852): the STOP went, reading to the `DONE`.
    DrainCtl {
        drain: DrainCtl,
    },
    Ended,
}

/// Where an `attach` reply lands (the `while True` of P1585 vs part A's straight-on read):
/// the alone decision (P1491) until the slot wait owns the request, its loop top after
/// (P1632's `continue`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AttachBack {
    /// Part A: the reply's match feeds the alone decision.
    Solo,
    /// Part B: the refresh re-attach returns to [`BatchState::AdmitTop`] (`batch_admit`).
    Admit,
}

/// One batch request, from the held prompt through its solo runs (part A).
#[derive(Clone, Debug)]
pub struct BatchCore {
    pub(super) facts: EngineFacts,
    pub(super) spec: SessionSpec,
    pub(super) state: BatchState,
    /// The solo run's control read, live only in `SoloRun`.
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
    /// `meet`: per slot, the prompt tokens its idle conversation covers (P1449).
    pub(super) meet: Vec<i64>,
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
    /// `slot`: the slot this request claimed or was handed (P1607, P1560); its end frees it
    /// (P1863-1866, `end_run`).
    pub(super) admit_slot: Option<usize>,
    /// Where an `attach` reply lands: the alone decision until `continue_in_slot` hands the
    /// request to the slot wait, that wait's loop top from there on (P1491, P1632).
    pub(super) attach_back: AttachBack,
    /// The polled `cancel`/`stop_soon` events (Python's `cancel.is_set()`, `stop_soon.is_set()`).
    pub(super) events: PollEvents,
}

impl BatchCore {
    /// `_hold_prompt`'s send (P1883-1898): ids go as `PROMPTI[ img] <ids>`, a text prompt as
    /// `PROMPT <bytes><header_words>` with the body on the next line.  The text path's
    /// `settle` (P1432-1434) is the glue's: the core takes `max_new` as already settled.
    #[must_use]
    pub fn start(spec: &SessionSpec, facts: &EngineFacts, now: Now) -> (Self, Vec<Output>) {
        let cmd = match &spec.prompt {
            Prompt::Ids(ids) => Command::PromptI {
                ids: ids.clone(),
                img: spec.embeddings.is_some(),
            },
            Prompt::Text(text) => Command::Prompt {
                plain: text.plain.clone(),
                cuts: text.cuts.clone(),
                body: text.body.clone(),
            },
        };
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
            admit_slot: None,
            attach_back: AttachBack::Solo,
            events: PollEvents::default(),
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
            BatchState::Holding { since } => {
                if self.facts.silence_s > 0.0 {
                    Some(plus(*since, self.facts.silence_s))
                } else {
                    None
                }
            }
            BatchState::WaitCtl { beat, .. } => Some(plus(*beat, HEARTBEAT_S)),
            BatchState::Matching { drain, .. } | BatchState::DrainCtl { drain } => drain.deadline(),
            BatchState::SoloRun => self.ctl.as_ref().and_then(CtlRun::deadline),
            BatchState::AdmitWait { beat } => Some(plus(*beat, SLOT_WAIT_S)), // P1622's 10 s cap
        }
    }

    fn finished(&self) -> bool {
        matches!(self.state, BatchState::Ended)
    }
}

impl BatchCore {
    /// The held-prompt reply wait (P1902-1914).  A cancel is only remembered: Python checks it
    /// nowhere in this stretch, and a consumer close has no suspension point here to land on.
    fn step_holding(&mut self, now: Now, input: I, since: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        match input {
            I::Prompt(line) => match line {
                L::PromptHandle { handle, n } => {
                    self.handle = handle;
                    self.held_ok = true;
                    self.n = n;
                    self.enter_wait_ctl(now, board, out); // P1481
                }
                L::PromptErr(err) => {
                    // `request_err(err)` (P1905-1907, P1913-1915) with `split_err`
                    // (errors.py:8-20): the code prefix is stripped first, and BOTH the
                    // `REQUEST_ERRS` classification and the message use the stripped message;
                    // only `raw` keeps the unsplit text (as `err_of` does, wire.rs).  No hold
                    // ever completed: the finally never saw a handle, so no PFREE, nothing to
                    // release.
                    let message = split_err(&err).2;
                    let request = REQUEST_ERRS.iter().any(|p| message.starts_with(p));
                    self.state = BatchState::Ended;
                    out.push(Output::End(End::Error(request_or_engine(request, message, err))));
                }
                L::Other(s) if s.starts_with("PROMPT ") => {
                    // `int(f[1]), int(f[2])` refused: EngineError (P1911-1914), before the hold.
                    let message = format!("the engine's reply to a prompt was not understood: {s}");
                    self.state = BatchState::Ended;
                    out.push(Output::End(End::Error(SessionError::Engine { message, raw: s })));
                }
                L::Logprobs(_)
                | L::Token(_)
                | L::Pt { .. }
                | L::Pp { .. }
                | L::Pl { .. }
                | L::Resume(_)
                | L::Done(_)
                | L::Badm { .. }
                | L::Bwait(_)
                | L::Bt { .. }
                | L::Bp { .. }
                | L::Bdone(_)
                | L::Yielded { .. }
                | L::Pmatch { .. }
                | L::Ready { .. }
                | L::Info(_)
                | L::Video { .. }
                | L::AutoFlags(_)
                | L::Vram(_)
                | L::TraceOk(_)
                | L::TraceErr(_)
                | L::EncOk(_)
                | L::EncErr(_)
                | L::Conv(_)
                | L::Xslot(_)
                | L::Xmap(_)
                | L::Xgap(_)
                | L::Reused(_)
                | L::Err(_)
                | L::Other(_) => {} // the prompt queue carries no such line (P515-560)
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
            I::Ctl(_) | I::Slot(_) | I::BoardChanged | I::ConsumerLeft => {}
        }
    }

    /// `_take_control` (P1345-1387): join the line and try once at once (Python's first
    /// `acquire(timeout=0.5)` precedes any wait), then retry on a board change or a poll tick,
    /// heartbeating every 10 s while waiting.
    pub(super) fn enter_wait_ctl(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        let ticket = board.enter_waiting(self.spec.session.clone(), self.size());
        self.state = BatchState::WaitCtl {
            ticket,
            after_epoch: None,
            beat: now,
        };
        self.on_wait_ctl_top(now, board, out);
    }

    /// One turn of the take loop (P1381-1385): the loop top checks the stored flags before any
    /// take - a remembered cancel closes the request with `return False` - else the lines are
    /// tried.  The direct `Cancel`/`ConsumerLeft` arms land on this same loop top.
    pub(super) fn on_wait_ctl_top(&mut self, now: Now, board: &mut SlotBoard, out: &mut Vec<Output>) {
        if self.events.cancel || self.events.left {
            self.leave_wait_ctl(board);
            let last = self.tally.last.clone();
            self.end_run(End::Done { last }, true, true, now, board, out); // `return False` (P1381-1382)
            return;
        }
        self.try_hold_ctl(now, board, out);
    }

    pub(super) fn leave_wait_ctl(&mut self, board: &mut SlotBoard) {
        if let BatchState::WaitCtl { ticket, .. } = self.state {
            board.leave_waiting(ticket);
        }
    }
}

/// `Now` plus seconds, spelled out (allow.rs's convention for Python's float seconds).
fn plus(now: Now, secs: f64) -> Now {
    Now(now.0 + Duration::from_secs_f64(secs))
}
