//! The session task's control-line book (R4, `logs/briefs/la4-r4-sleep.md`): the
//! one `VRAM`/`SLEEP`/`WAKE` command in flight and its answer bound, run from the
//! [`session_run`](super::session_run) loop - the run half of the split, as
//! [`session_run_steps`](super::session_run_steps) is the steps' half. It lives
//! apart from [`session_task`](super::session_task) because the task type is the
//! [`session_run`](super::session_run)'s and a module pair may only depend on each
//! other one way (the cycles test).

use std::time::Duration;

use crate::backend::{SlotLive, SlotRow, SlotTable};
use crate::basalt::session::Now;

use crate::basalt::wire;
use crate::outcome::EngineError;

use super::owner_send;
use super::session_run::{unlink_resolved, Channel, Event, Task};
use super::session_run_live::prompt_len;
use super::session_task::{CtlCommand, CtlOutcome, PendingCtl, SessionJob};
use super::sleep_book::SuspendState;

// Every method here is an `impl Task` one, like `session_run_steps`: cargo-modules
// attributes impl methods to the type's module, so an `impl` on a
// [`session_task`](super::session_task) type living here would draw the cycle edge
// the cycles test forbids.
impl Task {
    /// One job off the channel: a request starts unless the sleep book has left `Awake` (the fix
    /// run fe3 NEW-1) or a command holds the lines, and a command runs only over an idle engine -
    /// the Python holds the FIFO and the lines around a VRAM/SLEEP/WAKE (P788-805), so what it
    /// would have held back answers the retryable `Busy` (the router retries for
    /// `PARK_BUSY_WAIT_S`).
    pub(super) async fn ctl_job(&mut self, job: SessionJob) {
        self.ctl_timeout();
        match job {
            SessionJob::Request(request) => {
                // `generate`'s first act is the `alive()` check (P2020,2024): over closed
                // control lines the request was not sent, and it must not create a core or
                // write GEN/PROMPT to a dead door. Fix 2 (retired admission): a RETIRED
                // engine (fix 1's `retired` - `_retire` sets `ended` at P921, before the
                // kill and the EOF) is not alive either: the request owes the same not-sent
                // death at once, never a write to the dead door.
                if self.ctl_closed || self.retired {
                    // TM9: no figures - Python restarts the engine in `ensure_loaded` or
                    // clears `busy` on a failed restart (`basalt @ 0db0a4faa serve/service.py`
                    // 1882-1884); the death-between race cannot be told apart here, and a
                    // retry on the new session would count the prompt twice.
                    // Fix 1: a resolved media request's combined file goes with
                    // the refusal - the request never reaches a core, so its
                    // side never unlinks it (service.py 1481-1485's unlink).
                    unlink_resolved(request.embeddings.as_ref());
                    request.producer.error(EngineError::Died {
                        note: super::session_task::NOT_SENT.to_string(),
                    });
                    request.producer.end();
                    return;
                }
                // The second, ORDERED sleep check (fix run fe3, DS re-check b NEW-1): the
                // `accepts_requests` gate of `generate_engine` and `SuspendBook::claim_sleep`
                // are not one step, so a request can pass that gate on the book `Awake`, the
                // sleep claim and its `SLEEP` can go out, the answer can clear `ctl_pending`
                // below, and only then may this task take the request. This is the one place
                // requests and control commands pass in order, so the state goes here too, at
                // the moment the core would start: a request taken over anything but `Awake`
                // answers the same `Asleep` as the early gate and opens no core. Python: the
                // service holds its FIFO across the whole sleep and `ProcessEngine.sleep` runs
                // inside one `sleep_lock` (`basalt @ 0db0a4faa, serve/engine/process.py`
                // P788-805, `sleep_lock` P793), so no request is ever dispatched to an engine
                // between its `SLEEP` and the driver's suspend. A request taken while `Awake`
                // has a core by the time the `SLEEP` arrives, and answers `Busy` as ever.
                // The state is copied out: no watch borrow may reach an await.
                let book = *self.suspend.borrow();
                if book != SuspendState::Awake {
                    // TM9: no figures - Python wakes first (serve/service.py 489-491) and a
                    // failed wake's GpuBusy clears `busy` before the raise (1881-1885), so
                    // its `finally` (2282) adds nothing.
                    // Fix 1: a resolved media request refused here loses its
                    // combined file with the refusal, as every other way out
                    // does.
                    unlink_resolved(request.embeddings.as_ref());
                    request.producer.error(EngineError::Asleep);
                    request.producer.end();
                    return;
                }
                if self.ctl_pending.is_some() {
                    // TM9: no figures - Python holds this request on the FIFO before
                    // `busy=True` (serve/service.py 1826, 1852); the `finally` never runs for
                    // a request still queued.
                    // Fix 1: a resolved media request refused here (no `GENI`
                    // over a command in flight) loses its combined file with
                    // the refusal; the client's retry finds every payload in
                    // the cache, so the pipe never runs a second time for it.
                    unlink_resolved(request.embeddings.as_ref());
                    request.producer.error(EngineError::Busy);
                    request.producer.end();
                    return;
                }
                self.add(*request).await;
            }
            SessionJob::Ctl(command) => self.ctl_take(command).await,
            // `MV1b` slice 5: an `ENC`/`ENCV` job takes the next free moment -
            // Python's `_encode` waits for the FIFO and the `ctl` lock rather
            // than being refused (process.py:934-940), so this queues it.
            SessionJob::Encode(command) => self.enc_job(command).await,
            SessionJob::Side(command) => self.side_job(command).await,
            // The slot table read (R6): the board answers as it stands - the
            // `/slots` view never waits on the run, it reports it.
            SessionJob::Slots(reply) => {
                // Python counts the engine's queue only for a batch engine
                // (`waiting = depth() if total and depth else 0`, S1083-1084):
                // a solo session's board also counts control-line waiters, so
                // it reports no depth, the trait default (lane A review).
                let _ = reply.send(SlotTable {
                    rows: slot_rows(self),
                    queue_depth: (self.board.batch > 0).then(|| depth_of(self.board.queue_depth())),
                });
            }
        }
    }

    /// One engine line: while a command is in flight the control lines are its reply,
    /// as `_control` reads `self.lines` only holding the `ctl` lock (P1070-1164).
    pub(super) async fn ctl_event(&mut self, event: Event) {
        self.ctl_timeout();
        self.enc_timeout();
        let Some(what) = self.ctl_pending.as_ref().map(|pending| pending.what.clone()) else {
            self.on_event(event).await;
            return;
        };
        match &event {
            Event::Ctl(line) => {
                if let Some(outcome) = ctl_answer(line.text.trim(), &what) {
                    if let Some(pending) = self.ctl_pending.take() {
                        let _ = pending.reply.send(outcome);
                    }
                    return;
                }
                // A line that is neither this command's `VRAM ` answer nor an `ERR` is
                // `_vram_command`'s to read past and drop (P847-861: the loop has no `else`,
                // it just reads on): it must NOT fall through to `pending_ctl`, where the
                // next request would take it as its own control line.
                return;
            }
            // EOF is Python's `line is None`: the `EngineDied("the engine ended")`
            // of `_vram_command` (P858); the cores' Eof routing goes on as ever.
            Event::Closed(Channel::Ctl) => {
                if let Some(pending) = self.ctl_pending.take() {
                    let _ = pending.reply.send(CtlOutcome::Dead("the engine ended".to_string()));
                }
            }
            // The background encode's answer (C1a round 3b) is not a control line: a command in
            // flight holds the control lines alone, and the encode owes it nothing.
            // `MV1b` slice 5: an `ENC OK `/`ENC ERR ` reply is the encode waiter's line and
            // not a control line either - and an encode never runs beside a command in
            // flight (it waits for `ctl_pending` to clear), so the reply finds no job and
            // is dropped; it falls through to `on_event`, which routes it to the waiter.
            // `MV1b` slice 6: a parked media request's pipeline answer is no control line
            // either - it falls through to `on_event` like the encode's reply.
            // nor is a forced call's off-loop resolve answer (`session_run_forced.rs`).
            Event::Slot(..)
            | Event::Prompt(_)
            | Event::Closed(_)
            | Event::Encoded(_)
            | Event::Enc(_)
            | Event::Cache(_)
            | Event::Trace(_)
            | Event::Media(..)
            | Event::Forced(..) => {}
        }
        self.on_event(event).await;
    }

    /// Accept one command: `Dead` over a retired/closed engine (Python's `alive()`
    /// first line, P840 - ahead of any busy state), `Busy` over live work, `Dead`
    /// over a failed write (Python retires the engine when its `_send` raises,
    /// P842-844).
    pub(super) async fn ctl_take(&mut self, command: CtlCommand) {
        let CtlCommand { line, timeout, reply } = command;
        let what = line.split(' ').next().unwrap_or(line.as_str()).to_string();
        // `_vram_command`'s FIRST line: `if not self.alive()` (P840). A retired
        // engine is not alive - the command owes the alive refusal at once, never
        // a write to the dead door. Fix 3 (DS): this check comes AHEAD of the Busy
        // one below, because a retired engine's queued work is dead WITH it - a
        // `VRAM`/`SLEEP`/`WAKE` over a retired engine that still holds a queued
        // solo request or a live core would otherwise answer the retryable `Busy`,
        // and the router's retry would spin until the EOF drains the queue. `alive`
        // is the engine's own state, not the queue's, so it is answered first.
        if self.ctl_closed || self.retired {
            let _ = reply.send(CtlOutcome::Dead("the engine is not running".to_string()));
            return;
        }
        // `MV1b` slice 5: an encode in flight holds the lines the way a command in
        // flight does - Python's batch `_encode` takes the `ctl` lock first
        // (process.py:934-940), so a `VRAM`/`SLEEP`/`WAKE` over it is the busy
        // the router retries for.
        if self.ctl_pending.is_some()
            || self.enc_pending.is_some()
            || self.cores.iter().any(Option::is_some)
            || !self.solo_q.is_empty()
        {
            let _ = reply.send(CtlOutcome::Busy);
            return;
        }
        if !owner_send::request_write(&self.door, &format!("{line}\n")).await {
            // Fix 1: `_vram_command`'s failed `_send` RETIRES the engine
            // (`except EngineDied: self._retire(...)`, P841-843) - `ended`
            // before the EOF lands, so the encode jobs still waiting owe the
            // alive refusal, not a write to the dead pipe.
            self.retired = true;
            owner_send::stop_now(&self.door);
            let _ = reply.send(CtlOutcome::Dead(format!("the {what} command failed")));
            return;
        }
        let deadline = Now(self.now().0 + timeout);
        self.ctl_pending = Some(PendingCtl { what, deadline, reply });
    }

    /// The task's next wake: the soonest of the cores' deadlines, the command's
    /// answer bound (`_vram_command`'s `timeout`, P845-849) and - `MV1b` slice 5 -
    /// the encode job's answer bound (`_encode`'s `deadline`, P948).
    pub(super) fn ctl_wake(&self, next: Option<Duration>) -> Option<Duration> {
        let left = self
            .ctl_pending
            .as_ref()
            .map(|pending| pending.deadline.0.saturating_sub(self.now().0));
        let enc = self.enc_wake(None);
        let soonest = match (left, enc) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        match soonest {
            Some(left) => Some(next.map_or(left, |next| next.min(left))),
            None => next,
        }
    }

    /// Python's `_retire` of a timed-out command (P860-865): the engine that did
    /// not answer goes, and the wait loses to its death. Fix 1: the timeout is
    /// a `_retire` - `ended` (P921) is set BEFORE the stop, so the engine is
    /// not alive from here: the encode jobs still waiting owe the alive refusal
    /// ([`pump_enc`](super::session_run_enc::Task::pump_enc) drains them) and a
    /// new one is refused at the door ([`enc_job`](super::session_run_enc::Task::enc_job)).
    pub(super) fn ctl_timeout(&mut self) {
        let expired = self
            .ctl_pending
            .as_ref()
            .is_some_and(|pending| self.now() >= pending.deadline);
        if !expired {
            return;
        }
        self.retired = true;
        owner_send::stop_now(&self.door);
        if let Some(pending) = self.ctl_pending.take() {
            let _ = pending.reply.send(CtlOutcome::Dead(format!(
                "the engine did not answer the {} command",
                pending.what
            )));
        }
    }
}

/// The board as the trait's [`SlotRow`] table (R6): one row per slot the engine
/// opened - busy as the board holds it, `n_past` the `slot_held` count already
/// read (never negative), `n_ctx` the slot's context the INFO named (0 without
/// one); an engine without slots answers the empty table.
///
/// On top of the board's own view a row names its OWNER and what the engine knows
/// live of that request (TG1b-2; Python's `owners` and busy-row figures,
/// `basalt @ 0db0a4faa serve/service.py` 1104, 1162-1167): the tag of the request
/// the routing table puts in the slot, and - while it has a request side - the
/// prompt read so far (Python's `min(progress, prompt)` while the request reads: the
/// request's own `prefill_done`, capped at the prompt length [`prompt_len`] gives when
/// the length is known; and the prompt's own length once a token went out, since a
/// request that decodes has read its prompt - `Some(0)` when nobody knows its length)
/// and the draft windows of the finished passes beside the run in progress.
/// A slot with no owner, or whose core is draining (`live.req` is `None`: its consumer
/// already heard the last word), answers no owner and the default figures; this read
/// never unwraps.
fn slot_rows(task: &Task) -> Vec<SlotRow> {
    let board = &task.board;
    (0..board.batch)
        .map(|slot| {
            let live_req = task
                .slot_owner
                .get(slot)
                .copied()
                .flatten()
                .and_then(|id| task.cores.get(id))
                .and_then(Option::as_ref)
                .and_then(|live| live.req.as_ref());
            let (owner, live) = match live_req {
                Some(req) => {
                    // Python's busy-row progress (`basalt @ 0db0a4faa serve/service.py`
                    // 1162-1163): `min(progress, prompt)` while the request reads its prompt and
                    // the prompt's own count once it decodes - a request that is decoding has read
                    // its whole prompt, and a prompt whose length nobody knows reads as the 0 of
                    // an uncounted prompt, never as no figure at all.
                    let counting = prompt_len(req);
                    let reading = match counting {
                        Some(len) => req.prefill_done.map(|read| read.min(len)),
                        None => req.prefill_done,
                    };
                    (
                        req.request.tag,
                        SlotLive {
                            prefill_done: if req.sent.first_sent {
                                Some(counting.unwrap_or(0))
                            } else {
                                reading
                            },
                            windows: req.win_done.0.saturating_add(req.win_run.0),
                            window_tokens: req.win_done.1.saturating_add(req.win_run.1),
                        },
                    )
                }
                None => (None, SlotLive::default()),
            };
            SlotRow {
                id: u32::try_from(slot).unwrap_or(u32::MAX),
                busy: board.busy[slot],
                n_ctx: u32::try_from(task.facts.slot_context.unwrap_or(0)).unwrap_or(0),
                n_past: u32::try_from(board.held[slot]).unwrap_or(0),
                owner,
                live,
            }
        })
        .collect()
}

/// The board's queue depth (`queue_depth`: the waiting requests plus the
/// admission queue, P1941-1944) as the trait's count (TG1b-1): never negative -
/// a negative board figure reads 0. Shared with `session_run_steps`, which mirrors
/// the board into the metrics cell on every step.
pub(super) fn depth_of(raw: i64) -> u32 {
    u32::try_from(raw.max(0)).unwrap_or(u32::MAX)
}

/// One control line as `_vram_command` reads it (P847-861): the `VRAM k=v` line is
/// the answer, the `ERR` line the refusal in the engine's text (a default when it
/// wrote none), anything else a line the loop reads past.
fn ctl_answer(line: &str, what: &str) -> Option<CtlOutcome> {
    if line.starts_with("VRAM ") {
        return Some(CtlOutcome::Figures(wire::facts(line)));
    }
    if line.starts_with("ERR") {
        let why = line.chars().skip(4).collect::<String>();
        let why = why.trim();
        return Some(CtlOutcome::Refused(if why.is_empty() {
            format!("the engine refused the {what} command")
        } else {
            why.to_string()
        }));
    }
    None
}

#[cfg(test)]
mod depth_tests {
    use super::depth_of;

    /// TG1b-1: the board's queue depth as the trait's count, never negative.
    /// (A solo session sends no depth at all - S1084 - which the Slots arm's
    /// batch gate decides, not this conversion.)
    #[test]
    fn the_queue_depth_is_never_negative() {
        assert_eq!(depth_of(3), 3, "a depth of 3");
        assert_eq!(depth_of(0), 0, "no queue");
        assert_eq!(depth_of(-1), 0, "a negative board figure reads 0");
    }
}
