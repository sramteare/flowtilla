//! What one event does to the cores (the [`Task`] of [`session_run`](super::session_run), split by
//! the 400-line rule): where each routed line goes, what a core's [`Output`]s cost, and what an
//! event settles - the control lines their holder had not read, and the board every waiter looks
//! at again.
//!
//! The routing is the Python's, line for line: `_control` under the `self.ctl` lock (P1070-1164),
//! `prompt_lock` for the held-prompt answers (P1885) and `slot_thread` for a slot's queue
//! (P2000-2007, P1749).

use std::sync::atomic::Ordering;

use crate::basalt::session::{End, Input, Now, Output};
use crate::basalt::wire::{Command, EngineLine};
use crate::generate::Delta;

use super::owner_send;
use super::session_map::{claimed, engine_end_error, engine_error, pass_spec_of, spec_of};
use super::session_run::{Bound, Channel, Event, Live, Task};
use super::session_run_live::PassTally;
use super::session_task::SessionRequest;

impl Task {
    pub(super) async fn on_event(&mut self, event: Event) {
        match event {
            Event::Ctl(line) => self.pending_ctl.push_back(line.text),
            // `_hold_prompt`'s reply wait (P1902): the next hold in the order they were written.
            Event::Prompt(line) => {
                if let Some(id) = self.next_prompt() {
                    self.step(id, Input::Prompt(EngineLine::parse(&line.text))).await;
                }
            }
            Event::Slot(slot, line) => {
                self.board.slot_ends = self.ends.load(Ordering::Relaxed);
                if let Some(id) = self.slot_owner.get(slot).copied().flatten() {
                    self.step(id, Input::Slot(EngineLine::parse(&line.text))).await;
                }
            }
            // EOF is the `None` the reader's `finally` puts in every queue (P574-583): the request
            // that was not sent, the run cut short, the drain that ends "gone".
            Event::Closed(Channel::Ctl) => {
                self.ctl_closed = true;
                // A core that reads a slot queue gets its EOF from THAT queue's
                // `Closed(Slot(i))`, not the control EOF: `slot_q` is one queue per slot
                // and the pump `finally` ends each on its own `None` (P558-560, P574-583),
                // so the slot's last `BT`/`BDONE` still reach a core that owns a slot.
                for id in self.live() {
                    if self.reads_slot(id) {
                        continue;
                    }
                    self.step(id, Input::Eof).await;
                }
            }
            Event::Closed(Channel::Prompt) => {
                if let Some(id) = self.next_prompt() {
                    self.step(id, Input::Eof).await;
                }
            }
            Event::Closed(Channel::Slot(slot)) => {
                if let Some(id) = self.slot_owner.get(slot).copied().flatten() {
                    self.step(id, Input::Eof).await;
                }
            }
        }
    }

    /// A new request: its `SessionSpec` and its core. On a batched engine that is the
    /// `BatchCore` with the held prompt it sends first (P1417-1867, P1883-1898); on a solo one
    /// the request runs only when the control lines are free (P2017-2033 dispatches to the
    /// inline solo path, which reads the single `self.lines` queue), so while one core lives the
    /// request waits in [`Task::solo_q`].
    pub(super) async fn add(&mut self, request: SessionRequest) {
        if self.solo && self.cores.iter().any(Option::is_some) {
            self.solo_q.push_back(request);
            return;
        }
        self.start(request).await;
    }

    /// Start one request's core: batched or solo by the READY slot count, its sink, and the
    /// first outputs (the held prompt, or the solo `GEN`/`GENI`/`GENT` head, P2034-2047).
    pub(super) async fn start(&mut self, request: SessionRequest) {
        let SessionRequest { request, producer } = request;
        // The sink is made BEFORE the core (LE1b r1b): its `first_pass` words may REPLACE the
        // request's own for the first GEN (session_task.rs 109-116), and the `SinkFacts` it is
        // made from do not depend on the core. What the session knows when it makes the sink:
        // the engine's READY context (`EngineFacts::max_context`, the `i64::from(ready.max_context)`
        // of session_map.rs 44) and the prompt's token count when the input is ids.
        let facts = super::session_task::SinkFacts {
            max_context: u32::try_from(self.facts.max_context).unwrap_or(u32::MAX),
            prompt_len: match &request.input {
                crate::generate::Prompt::Tokens(ids) => u32::try_from(ids.len()).unwrap_or(u32::MAX),
                crate::generate::Prompt::Text(_) | crate::generate::Prompt::Messages(_) => 0,
            },
            // The ids the session holds today are the request's own `Prompt::Tokens` (LE4's
            // rendered ids come later); a text prompt leaves them None.
            prompt_ids: match &request.input {
                crate::generate::Prompt::Tokens(ids) => Some(std::sync::Arc::from(ids.as_slice())),
                crate::generate::Prompt::Text(_) | crate::generate::Prompt::Messages(_) => None,
            },
            // The session's own batch answer (S2241: a batched engine skips the reasoning ban).
            batched: !self.solo,
        };
        // A request `spec_of` refuses (a message list) ends before its sink is made: the maker
        // runs for accepted requests only (the sink maker's contract, review finding 3).
        let own_spec = match spec_of(&request) {
            Ok(spec) => spec,
            Err(error) => {
                producer.error(error);
                producer.end();
                return;
            }
        };
        let mut sink = (self.sinks)(&request, &facts);
        // The sink's first pass words (`LE1b`): they must carry `prompt: None` - pass 1 is the
        // request's own prompt - and a `Some` prompt there is treated as `None`.
        let words = sink.first_pass();
        debug_assert!(
            words.as_ref().is_none_or(|words| words.prompt.is_none()),
            "a first_pass must keep the request's own prompt (PassWords.prompt: None, session_task.rs 110-112)"
        );
        let words = words.filter(|words| words.prompt.is_none());
        let spec = match words {
            None => own_spec,
            Some(words) => match pass_spec_of(&request, &words) {
                Ok(spec) => spec,
                Err(error) => {
                    producer.error(error);
                    producer.end();
                    return;
                }
            },
        };
        let (core, start) = self.new_core(&spec);
        // A core's place is its id for its whole life: a free place is taken, else the table grows.
        let free = self.cores.iter().position(Option::is_none);
        let id = free.unwrap_or_else(|| {
            self.cores.push(None);
            self.cores.len() - 1
        });
        // The silence clock starts with the run: from here the engine owes this request its
        // first token within `first_token` (R3b concern 3; armed at the START, like Python's
        // `silence` budget P2050 starting when the request is written - not at the submit,
        // which on a solo engine may have waited in the queue for another run).
        let first = Now(self.now().0 + self.bounds.first_token);
        if let Some(empty) = self.cores.get_mut(id) {
            *empty = Some(Live {
                core,
                sink,
                producer,
                stop_delivered: 0,
                bound: Bound::First { at: first },
                stalled: false,
                sink_stop: false,
                request,
                passes: PassTally::default(),
                next: None,
            });
        }
        self.act(id, start).await;
    }

    /// The solo engine's free control lines: the next queued request takes them (P2017-2033's
    /// next `generate` starts once the last one's `finally` has read its DONE). Never called on
    /// a batched engine, whose queue is always empty.
    pub(super) async fn pump_solo(&mut self) {
        if !self.solo {
            return;
        }
        // Over the engine's EOF the next queued request must NOT start: a `generate` that
        // runs after the engine died raises the not-sent `EngineDied` (P2020,2024), and the
        // loop's exit ends the queue that way (F1). Starting it here would hand it a dead
        // door and a stream that never speaks.
        if self.ctl_closed {
            return;
        }
        // A `start` that refused the request (a message prompt) made no core: take the next.
        while self.cores.iter().all(Option::is_none) {
            let Some(request) = self.solo_q.pop_front() else {
                break;
            };
            self.start(request).await;
        }
    }

    /// Feed one input to one core and act on everything it asks for. The core goes when it is
    /// `finished()` - after its drain, not at its `End` (design "keep stepping a core after its
    /// End until `finished()`").
    pub(super) async fn step(&mut self, id: usize, input: Input) {
        let held_lines = self.board.ctl_free;
        let now = self.now();
        let mut out = Vec::new();
        if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
            live.core.step(now, input, &mut self.board, &mut out);
        }
        self.act(id, out).await;
        // The `self.ctl` lock moved inside this core's step: it is the new holder, or the holder
        // that just gave the lines back (P1359 acquire, P1393 release).
        match (held_lines, self.board.ctl_free) {
            (true, false) => self.ctl_owner = Some(id),
            (false, true) if self.ctl_owner == Some(id) => self.ctl_owner = None,
            _ => {}
        }
        if self
            .cores
            .get(id)
            .and_then(Option::as_ref)
            .is_some_and(|live| live.core.finished())
        {
            // The drain is over: the request either goes (`drop_core`) or, between two of its
            // passes, starts the next one here (`LE1b` r1b, `session_run_passes`).
            self.end_pass_or_drop(id).await;
        }
    }

    /// Everything the world owes the cores for one batch of [`Output`]s.
    pub(super) async fn act(&mut self, id: usize, outputs: Vec<Output>) {
        for output in outputs {
            match output {
                Output::Send(cmd) => self.send(id, cmd).await,
                Output::Token { id: token, logprobs } => {
                    // The run speaks: the first-token bound is spent, and from now the gap
                    // between two outputs carries the stall bound (R3b concern 3).
                    let stall_at = Now(self.now().0 + self.bounds.stall);
                    if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
                        live.bound = Bound::Stall { at: stall_at };
                        let delta = live.sink.push(u32::try_from(token).unwrap_or(u32::MAX), logprobs);
                        // A full channel is the too-slow request: `Producer::delta` raises the
                        // cancel itself, the stop watch hands it to the core as `Input::Cancel`,
                        // and the request ends on the engine's own `DONE` behind the STOP.
                        live.producer.delta(&delta).ok();
                        // A sink stop is NOT a client cancel: raising the producer's cancel bit
                        // here would make `Producer::delta` (generate.rs 820) refuse the tail the
                        // `finish` releases at the end. The task remembers the stop and
                        // `deliver_stops` hands the core the one `Input::Cancel` - the same input
                        // a client cancel reaches it as.
                        if live.sink.wants_stop() {
                            live.sink_stop = true;
                        }
                    }
                }
                // The heartbeat is Python's `yield None` (P2077-2079, P2090, P2099, P2110): the
                // stream's keepalive, an empty Delta. The read-progress note is the request's
                // own display: R6.
                Output::Heartbeat => {
                    if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
                        // The keepalive goes to the CONSUMER; it is not engine liveness - the
                        // core emits it precisely because the engine went quiet - so the stall
                        // bound is not pushed forward by it.
                        live.producer.delta(&Delta::default()).ok();
                    }
                }
                // The read-progress note is the engine's own note of a window that came: it
                // pushes the stall bound like a token does (R3b concern 3); the note itself
                // is the request's own display: R6.
                Output::Progress(_) => {
                    let stall_at = Now(self.now().0 + self.bounds.stall);
                    if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
                        live.bound = Bound::Stall { at: stall_at };
                    }
                }
                // `_mark_silent` + `_kill_silent` (P2165-2180): the reason is stored as the
                // silent note BEFORE the kill (P2172) and the engine goes at once, through
                // the BARE KILL - no QUIT and no TERM for an engine that lost step.
                Output::KillEngine { reason } => owner_send::kill_silent(&self.door, reason),
                Output::End(end) => self.finish(id, end),
            }
        }
    }

    /// One stdin write, in the order the cores asked for it (`Send` is a core's only way out and
    /// the owner thread is the sole writer). A failed write is passed over like the Python's
    /// `except OSError: pass` (P490-491): the engine's own end arrives as EOF.
    async fn send(&mut self, id: usize, cmd: Command) {
        if let Some(slot) = claimed(&cmd) {
            if let Some(slot_owner) = self.slot_owner.get_mut(slot) {
                *slot_owner = Some(id);
            }
        }
        // `prompt_lock`: the next reply belongs to this hold (P1885).
        if matches!(cmd, Command::Prompt { .. } | Command::PromptI { .. }) {
            self.prompt_q.push_back(id);
        }
        let (head, body) = cmd.to_parts();
        let mut bytes = head.into_bytes();
        bytes.push(b'\n');
        if let Some(raw) = body {
            bytes.extend_from_slice(&raw);
        }
        owner_send::request_write_bytes(&self.door, &bytes).await;
    }

    /// The `End`: the sink's last text, then the request's end on its own stream - and the engine
    /// has released the request, so [`Producer::end`](crate::generate::Producer::end) goes
    /// whatever ended it. The core STAYS: its `finally` still reads lines, and [`Task::step`] drops
    /// it when it reports `finished()` (design "keep stepping a core after its End until
    /// `finished()`").
    fn finish(&mut self, id: usize, end: End) {
        let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) else {
            return;
        };
        live.bound = Bound::Over;
        // A stalled stream already said its last word (the `TimedOut`); the core's drain may
        // still see the engine's own end, and that is the second terminal event the producer
        // would refuse anyway - here it is simply nothing.
        if live.stalled {
            return;
        }
        match end {
            // IR-1/2/9 r2: `basalt @ 0db0a4faa, serve/service.py 2130-2137` raises
            // `EngineError` when a pass's DONE says "error" or "room" - the request ends with
            // the Error terminal, no Done, no sink `finish` and no next pass, whatever pass it
            // is in. Otherwise the pass loop (`LE1b` r1b): the figures join the tally, then the
            // sink's `next_pass` decides - `Some` words wait for this core's drain to start the
            // next GEN, `None` ends the reply with the ONE Done of the tallied figures.
            End::Done { last } => match engine_end_error(&last) {
                Some(engine_err) => live.producer.error(engine_err),
                None => live.pass_done(&last),
            },
            // An error ends the request whatever pass it is in.
            End::Error(session_error) => live.producer.error(engine_error(&session_error)),
        }
        // A pass that goes on to another one has no end owed yet: the producer stays open
        // (the Python's generator yields on, S2236-2270).
        if live.next.is_none() {
            live.producer.end();
        }
    }

    /// The core is gone, and with it every claim it held. The lines go back in the core's own
    /// `finally` before its end; clearing here is the guard, not the release.
    pub(super) fn drop_core(&mut self, id: usize) {
        if self.cores.get(id).and_then(Option::as_ref).is_none() {
            return;
        }
        self.cores[id] = None;
        self.release_claims(id);
    }

    /// What one core held on the routing tables: its place in the prompt line, the slots whose
    /// lines it read, the control lines. The pass loop clears these between two passes of the
    /// SAME request (`LE1b` r1b): the new core claims them again with its own writes.
    pub(super) fn release_claims(&mut self, id: usize) {
        self.prompt_q.retain(|&waiter| waiter != id);
        for slot_owner in &mut self.slot_owner {
            if *slot_owner == Some(id) {
                *slot_owner = None;
            }
        }
        if self.ctl_owner == Some(id) {
            self.ctl_owner = None;
        }
    }
}
