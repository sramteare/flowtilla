//! The session task's encode book (`MV1b` slice 5): the one `ENC`/`ENCV` job in
//! flight and the jobs waiting for the lines, run from the
//! [`session_run`](super::session_run) loop - the run half of the split, as
//! [`session_run_ctl`](super::session_run_ctl) is the control commands' half.
//! Python's `_encode` (process.py:930-965) is the whole shape this mirrors: the
//! caller holds the service FIFO and - batched - the `ctl` lock across the
//! round trip (P934-940), one `ENC OK ` line is owed per image (P905), one for
//! the video (P909), an `ENC ERR ` aborts the batch as the engine's `ValueError`
//! (P955-956), and a read that runs out its `ENC_TIMEOUT_S` retires the engine:
//! "a late reply leaves the command stream unsafe to reuse, so the next request
//! restarts a fresh one" (P919-929).
//!
//! Rust has no FIFO to hold: the encode replies own a queue of their own
//! (reader.rs's `Dest::Enc`, process.py:571 behind the FIFO), so the lines can
//! never land in `pending_ctl`, be dropped by the `ctl_pending` rule, or reach a
//! request's core. What the FIFO gave Python, the queue gives here structurally.
//!
//! It lives apart from [`session_task`](super::session_task) because the task type
//! is the [`session_run`](super::session_run)'s and a module pair may only depend
//! on each other one way (the cycles test).

use std::time::Duration;

use crate::basalt::session::Now;
use crate::basalt::wire::EngineLine;

use super::lines::RoutedLine;
use super::owner_send;
use super::session_run::Task;
use super::session_task::{EncodeCommand, EncodeOutcome, PendingEnc};

// Every method here is an `impl Task` one, like `session_run_ctl`: cargo-modules
// attributes impl methods to the type's module, so an `impl` on a
// [`session_task`](super::session_task) type living here would draw the cycle edge
// the cycles test forbids.
impl Task {
    /// One encode job off the channel (`MV1b` slice 5): Python's `_encode` raises
    /// `EngineDied("the engine is not running")` over closed control lines
    /// (P931-932, the `alive()` check), and otherwise waits for the lines -
    /// the FIFO and, batched, the `ctl` lock (P934-940) - which here is the
    /// [`enc_q`](Task::enc_q): the job takes the next free moment, it is never
    /// refused for the lines being held.
    pub(super) async fn enc_job(&mut self, command: EncodeCommand) {
        // `_encode`'s first line: `if not self.alive()` (P931). Fix 1: a
        // RETIRED engine (an encode or command timeout - `_retire` sets
        // `ended`, P921) is not alive either, and `ended` is set BEFORE the
        // EOF lands: the job owes the alive refusal at once, never a write to a
        // pipe that will not answer.
        if self.ctl_closed || self.retired {
            let _ = command
                .reply
                .send(EncodeOutcome::Dead("the engine is not running".to_string()));
            return;
        }
        self.enc_q.push_back(command);
        self.pump_enc().await;
    }

    /// Whether the lines are the encode's to take this moment: no command in
    /// flight (`ctl_take` answers `Busy` over an encode in flight, and an encode
    /// waits for a command's answer - the two never overlap), no other encode in
    /// flight (one job per engine), and on a solo engine no live core - Python's
    /// FIFO means the encode happens between requests (P905-909's docstrings),
    /// and a solo core reads the control lines this job's replies would land
    /// beside.
    ///
    /// A batched engine's live cores do NOT hold the encode back: they run on
    /// their slot queues (process.py:560-568), not on the control lines, so the
    /// encode's line and replies never cross theirs (the design report §2:
    /// "Issuing while a request is loaded: allowed for batch cores"). Python's
    /// `_take_control` would still wait for the `ctl` lock a core holds through
    /// its admission and prompt read (P1345-1368); the dedicated encode queue
    /// makes that wait unnecessary here - a documented divergence, the lines
    /// cannot collide either way.
    ///
    /// Fix 1: queued REQUESTS no longer hold the encode back either - the
    /// reservation in [`pump_solo`](Task::pump_solo) gives a waiting encode its
    /// turn ahead of them, so a `solo_q` refilled by new arrivals cannot
    /// starve the queue. The wording matters (fix 2 review): this is the
    /// anti-starvation RESERVATION, not Python's FIFO re-created. Python has
    /// ONE queue - the service FIFO - and its order is strict arrival order:
    /// an encode that arrived before a request wins, and one that arrived
    /// after loses. Rust has two queues and no cross-queue arrival stamp, so
    /// the reservation approximates the FIFO: a live core always wins (Python
    /// agrees), then a waiting encode beats EVERY queued request - including
    /// one that arrived before it, the documented divergence - and the queued
    /// requests run in their own arrival order after it. Fix 2 completes the
    /// picture from the other side: [`add`](super::session_run_steps::Task::add)
    /// queues solo arrivals while an encode is in flight or waiting, so a new
    /// request never cuts beside one either.
    ///
    /// Fix 3 (honesty): the protection is ONE-SIDED. The reservation stops queued
    /// requests from starving a WAITING encode, but nothing caps `enc_q` itself -
    /// encodes pile up behind the one encode slot without bound (backpressure
    /// lives on admission, not on the queue). Python's single service FIFO bounds
    /// BOTH directions at once: encodes and requests share one arrival-ordered
    /// queue, so neither starves the other and growth is just the arrival order.
    /// Rust's two-queue split buys the reservation's fairness at the cost of an
    /// uncapped encode queue - a documented divergence, not a parity claim.
    fn enc_free(&self) -> bool {
        if self.ctl_pending.is_some() || self.enc_pending.is_some() {
            return false;
        }
        if self.solo && self.cores.iter().any(Option::is_some) {
            return false;
        }
        true
    }

    /// The encode jobs waiting for the lines take the next free moment: one at
    /// a time (the single slot), in the order they arrived (the FIFO), each
    /// written through the owner door exactly as a control command is
    /// (`ctl_take`). A failed write is Python's `_send` raising over the gone
    /// pipe (P485-491): the engine goes, the job answers its death.
    pub(super) async fn pump_enc(&mut self) {
        // Fix 1: the engine was retired (a timeout, a failed write): the jobs
        // still waiting never reach a pipe that would answer them - Python's
        // `_encode` opens with the `alive()` check (P931-932) and `_retire`
        // sets `ended` (P921), so each answers the alive refusal at once
        // instead of queueing behind a dead door to earn "the {what} command
        // failed" or the not-sent death.
        if self.retired {
            self.drain_retired_enc();
            return;
        }
        // Fix 2: every path below returns - the failed write drains the queue
        // and ends the pump instead of feeding the next job to the dead door -
        // so the pump takes at most one job per turn, no loop.
        if self.enc_pending.is_none() {
            let Some(command) = self.enc_q.pop_front() else {
                return;
            };
            if !self.enc_free() {
                self.enc_q.push_front(command);
                return;
            }
            let EncodeCommand {
                line,
                what,
                replies,
                timeout,
                reply,
            } = command;
            if !owner_send::request_write(&self.door, &format!("{line}\n")).await {
                // `ctl_take`'s failed write (P842-844): the engine ends, the
                // job owes its caller the death. Fix 1: the stop is a kill -
                // the engine is retired from here. Fix 2: the failed write is
                // `_vram_command`'s `except EngineDied: self._retire(...)`
                // (P841-843) - and the jobs still waiting owe the alive
                // refusal AT ONCE: the `continue` would feed them to the dead
                // door one write at a time ("the {what} command failed" each),
                // where Python's next `_encode` raises the `alive()` refusal
                // (P931-932) over `ended`.
                self.retired = true;
                owner_send::stop_now(&self.door);
                let _ = reply.send(EncodeOutcome::Dead(format!("the {what} command failed")));
                self.drain_retired_enc();
                return;
            }
            self.enc_pending = Some(PendingEnc {
                what,
                replies,
                got: Vec::new(),
                deadline: Now(self.now().0 + timeout),
                reply,
            });
        }
    }

    /// One `ENC OK `/`ENC ERR ` reply (reader.rs's `Dest::Enc`): the encode
    /// waiter's line and nowhere else. Python's `_encode` read loop (P948-962):
    /// an `ENC ERR ` aborts the batch at once with the engine's `ValueError`,
    /// an `ENC OK ` joins the collected lines, and the job ends when the last
    /// owed line lands. A reply with no job in flight - a late one from a
    /// retired engine, which the FIFO would have kept out (P919-929) - is
    /// dropped here: the pipe stays clean for the next command.
    pub(super) fn enc_event(&mut self, line: &RoutedLine) {
        let parsed = EngineLine::parse(&line.text);
        // The `Dest::Enc` queue only ever carries the two reply lines, so this
        // reads them with `if let` and no wildcard arm: a line that is neither
        // (Python's `_encode` loop has no `else` for it either, P948-962 reads
        // on) is ignored, and a future `EngineLine` variant can never be matched
        // into this book by accident.
        if let EngineLine::EncOk(payload) = &parsed {
            let Some(pending) = self.enc_pending.as_mut() else {
                return;
            };
            // `got.append(line[4:])` (P954): the payload is what `wire.rs`'s
            // `EncOk` keeps - `OK <n> ...`, the `OK` and all.
            pending.got.push(payload.clone());
            let last = pending.got.len() >= pending.replies;
            if last {
                if let Some(done) = self.enc_pending.take() {
                    let _ = done.reply.send(EncodeOutcome::Lines(done.got));
                }
            }
            return;
        }
        if let EngineLine::EncErr(why) = &parsed {
            // `raise ValueError(...)` (P955-956): the batch aborts at the first
            // `ENC ERR `, the collected lines go with it - the Python's frame
            // raises out of the loop, `got` is lost.
            if let Some(done) = self.enc_pending.take() {
                let _ = done.reply.send(EncodeOutcome::Refused(why.clone()));
            }
        }
    }

    /// The task's next wake for an encode: the in-flight job's answer bound
    /// (`_encode`'s `deadline`, P948). Folded into [`ctl_wake`](Task::ctl_wake)
    /// there, where the loop reads it.
    pub(super) fn enc_wake(&self, next: Option<Duration>) -> Option<Duration> {
        let Some(pending) = &self.enc_pending else {
            return next;
        };
        let left = pending.deadline.0.saturating_sub(self.now().0);
        Some(next.map_or(left, |next| next.min(left)))
    }

    /// Python's `_retire` of a timed-out encode (P919-929, P951-953): the
    /// silent note FIRST - "a late reply leaves the command stream unsafe to
    /// reuse, so the next request restarts a fresh one" - then the bare kill,
    /// and the wait loses to its death. Fix 1: the engine is RETIRED from here
    /// (Python's `_retire` sets `ended`, P921 - `alive()` is false before the
    /// EOF lands): the jobs still waiting owe the alive refusal ([`pump_enc`]
    /// drains them), a new one is refused at the door ([`enc_job`]), and the
    /// retired engine's late reply finds no job in flight and is dropped
    /// ([`enc_event`](Self::enc_event)); the fresh engine the next request
    /// starts has queues of its own, so it can never read the old one's lines
    /// (`test_encode_timeout.py`'s shape).
    pub(super) fn enc_timeout(&mut self) {
        let expired = self
            .enc_pending
            .as_ref()
            .is_some_and(|pending| self.now() >= pending.deadline);
        if !expired {
            return;
        }
        let what = self
            .enc_pending
            .as_ref()
            .map_or(String::new(), |pending| pending.what.clone());
        // P921: `ended` is set by `_retire` before the kill - the same order
        // here, so no job submitted between the kill and the EOF is written to
        // the dead pipe.
        self.retired = true;
        // P924-925: the note is `why + "; the engine was retired"`, stored
        // BEFORE the kill, so the `Exited` note and `death_note` read it.
        owner_send::kill_silent(
            &self.door,
            format!("the {what} command timed out; the engine was retired"),
        );
        if let Some(pending) = self.enc_pending.take() {
            let _ = pending.reply.send(EncodeOutcome::Dead(format!(
                "the engine did not answer the {what} command"
            )));
        }
    }

    /// Fix 2: the alive refusal of every job still waiting - the retire's
    /// drain, shared by the loop's entry ([`pump_enc`](Self::pump_enc)), the
    /// failed-write branch and [`enc_eof`](Self::enc_eof)'s queued jobs: each
    /// answers "the engine is not running" (Python's `_encode` first line over
    /// `ended`, P921, P931-932), never another write to the dead pipe.
    fn drain_retired_enc(&mut self) {
        while let Some(command) = self.enc_q.pop_front() {
            let _ = command
                .reply
                .send(EncodeOutcome::Dead("the engine is not running".to_string()));
        }
    }

    /// The encode queue's EOF (the reader's `finally` `None`, process.py:574-583):
    /// Python's `_encode` raises `EngineDied("the engine ended")` over a `None`
    /// line (P952-953), and the jobs still waiting never reached the pipe -
    /// fix 1: they answer the alive refusal, not the not-sent death: Python's
    /// encoder over a dead engine raises `EngineDied("the engine is not
    /// running")` at `_encode`'s first line (P931-932, `alive()` is false over
    /// the gone process), and the not-sent text names a REQUEST's unwritten
    /// line. The EOF also retires the engine ([`enc_job`](Self::enc_job) and
    /// [`pump_enc`] read the flag beside `ctl_closed`).
    ///
    /// Fix 3 (retire->EOF safety): the engine is OFTEN already retired when this
    /// EOF lands - a failed write or a timeout set `retired` (and the write path
    /// drained `enc_q`) first. The EOF is then idempotent over that state, and the
    /// order of the two never double-answers a job: `retired` stays true, the
    /// `enc_pending` `take` answers nothing when the retire already answered it,
    /// and [`drain_retired_enc`](Self::drain_retired_enc) POPS each queued job, so
    /// whichever of retire / pump / EOF reaches a job first owns its answer and the
    /// rest find the queue empty. The EOF is the reader's `finally` - the last word
    /// on a dead engine, safe over any retire that got there first.
    pub(super) fn enc_eof(&mut self) {
        self.retired = true;
        if let Some(pending) = self.enc_pending.take() {
            let _ = pending.reply.send(EncodeOutcome::Dead("the engine ended".to_string()));
        }
        self.drain_retired_enc();
    }
}
