//! The pass loop of one request (`LE1b` r1b, the [`Task`] of
//! [`session_run`](super::session_run) - the 400-line rule split): where a pass's core is
//! replaced by the next pass's one, and the paths that end a request between its passes.
//!
//! Python runs the passes of a request in ONE generator loop
//! (`basalt @ 0db0a4faa, serve/service.py` 2236-2270 the next pass, 2105-2112 the `finally` that
//! STOPs and drains a pass to its DONE before anything else): the next pass starts where the
//! previous pass's core is gone - its drain read the DONE that ended it - and never before.

use crate::basalt::session::{Core, End, Now, Output, SessionError, SessionSpec, NOT_UNDERSTOOD};
use crate::outcome::EngineError;

use super::session_map::{engine_end_error, engine_error};
use super::session_run::{Bound, Live, RequestSide, Task};
use super::session_task::NOT_SENT;

/// What the drain of a pass's core owes its request: today's drop, the next pass, the end of
/// a request that was cancelled between its passes, or - C1a round 3b - nothing at all for a
/// request that PARKED waiting for the background encode of its prompt's ids.
enum PassEnd {
    Drop,
    Start,
    CancelledBetween,
    /// C1a round 3b: the request is parked on its prompt's ids. It keeps its finished core's
    /// place and starts nothing; [`Task::encoded`] resumes it when the encode answers.
    Parked,
}

impl Task {
    /// The core of one pass is built: solo or batched by the READY slot count, with the outputs
    /// its start asks for (the held prompt, or the solo `GEN`/`GENI`/`GENT` head, P2034-2047).
    /// [`Task::start`] builds the first pass's core here; the pass loop builds the next one.
    pub(super) fn new_core(&self, spec: &SessionSpec) -> (Box<dyn Core + Send>, Vec<Output>) {
        if self.solo {
            let (core, start) = crate::basalt::session::solo::SoloCore::start(spec, &self.facts, self.now());
            (Box::new(core), start)
        } else {
            let (core, start) = crate::basalt::session::batch::BatchCore::start(spec, &self.facts, self.now());
            (Box::new(core), start)
        }
    }

    /// A pass's core reported `finished()`: its drain is over, so what the request owes goes
    /// here - today's drop, or the next pass starting on the same id, sink and producer. A core
    /// whose request side is gone (`LE1b` r1c F1: the pass's END already ended the request or
    /// moved it on) is only a drain finishing: it drops.
    pub(super) async fn end_pass_or_drop(&mut self, id: usize) {
        let action = match self.cores.get(id).and_then(Option::as_ref) {
            Some(live) => match &live.req {
                None => PassEnd::Drop,
                // C1a round 3b: a request that PARKED at its pass end is WAITING for the
                // background encode of its prompt's ids, not done - it keeps its finished core's
                // place and starts nothing until `Event::Encoded` resumes it, so neither its
                // producer is ended nor its place dropped nor the next queued solo request given
                // the engine (Python's loop holds the engine across the whole generator, and the
                // request holds its slot while `ids()` tokenizes). A cancel or a leaving raised
                // while it waits ends it as a cancelled one does.
                Some(req) if req.parked.is_some() => {
                    if req.producer.cancelled() || req.producer.state().consumer_left() {
                        PassEnd::CancelledBetween
                    } else {
                        PassEnd::Parked
                    }
                }
                Some(req) => match &req.next {
                    // A stalled stream already said its last word (the `TimedOut`): no next pass.
                    Some(_) if req.stalled => PassEnd::Drop,
                    // A cancel or a leaving raised between the passes ends the request as a
                    // cancelled one does today: no second GEN, the Done through the sink's finish.
                    Some(_) if req.producer.cancelled() || req.producer.state().consumer_left() => {
                        PassEnd::CancelledBetween
                    }
                    Some(_) => PassEnd::Start,
                    None => PassEnd::Drop,
                },
            },
            None => return,
        };
        match action {
            PassEnd::Drop => {
                self.drop_core(id);
                self.pump_solo().await;
            }
            // The parked request's place is its own until the encode answers: nothing here.
            PassEnd::Parked => {}
            PassEnd::CancelledBetween => {
                if let Some(req) = self
                    .cores
                    .get_mut(id)
                    .and_then(Option::as_mut)
                    .and_then(|live| live.req.as_mut())
                {
                    req.next = None;
                    req.finish_between_passes();
                }
                self.drop_core(id);
                self.pump_solo().await;
            }
            PassEnd::Start => self.start_next_pass(id).await,
        }
    }

    /// The background encode of a rendered prompt's ids answered (C1a round 3b run 2a): the cell
    /// this place's request's sink reads is filled, and the request that PARKED at its pass end
    /// waiting for those ids is resumed through [`RequestSide::resumed`] - whose four answers are
    /// the pass end's own, so what follows is the pass end's own.
    ///
    /// C1a round 3b run 3b: a client cancel or leave raised WHILE the request is parked is read
    /// here FIRST - Python polls the cancel before the next `generate` (basalt @ 0db0a4faa,
    /// `serve/service.py` 2073: `ids()` is synchronous, then the cancel check, then the
    /// `generate`), so the encode's answer is the first thing this loop hears of it - and it ENDS
    /// the request as `end_pass_or_drop`'s `CancelledBetween` does, starting no pass.
    ///
    /// - the producer is cancelled or its consumer left: `finish_between_passes` ends the reply
    ///   as a cancelled one, the place goes over a finished core at once and over one still
    ///   draining the request side goes while the core keeps its claims to its own `BDONE`;
    /// - a next pass waiting: [`start_next_pass`](Self::start_next_pass), the same start a
    ///   `PassStep::Next` at a pass end gets - over a FINISHED core; over one still draining the
    ///   request side MOVES to a new core ([`move_next_pass`](Self::move_next_pass)) exactly as
    ///   [`finish`]'s drain path does, the old core keeping its claims until its own `BDONE`;
    /// - parked once more (the cell still empty): nothing, the place stays;
    /// - the reply ended, or the encode failed it: the producer's end is owed here as it is at a
    ///   pass end, and the place goes over a finished core at once - over one still draining the
    ///   request side goes and the core keeps its claims to its own `BDONE` (`finish`'s rule).
    ///
    /// A place with no request, or one that is not parked, owes nothing: the encode of a request
    /// that ended before the ids arrived (a cancel, an engine error, a reply that finished)
    /// changes nothing, and the cell it filled is read by no sink.
    pub(super) async fn encoded(&mut self, id: usize) {
        let Some(live) = self.cores.get(id).and_then(Option::as_ref) else {
            return;
        };
        if live.req.as_ref().is_none_or(|req| req.parked.is_none()) {
            return;
        }
        // The parked pass's core may still be draining (the batch release's "wait", `LE1b`
        // r1c F1): the resumed end is the cancelled one's only over a drain that came.
        let draining = !live.core.finished();
        // C1a round 3b run 3b: a cancel or a leaving raised WHILE the request waits is read here,
        // before the resume - Python polls the cancel before the next `generate`
        // (basalt @ 0db0a4faa, serve/service.py 2073), so the encode's answer is the first word
        // this loop hears of it - and it ENDS the request as `end_pass_or_drop`'s
        // `CancelledBetween` does: no second GEN, the cancelled end through the sink's `finish`,
        // the place gone over a finished core at once and, over one still draining, the request
        // side left while the core keeps its claims to its own `BDONE` (`finish`'s drain path).
        if live
            .req
            .as_ref()
            .is_some_and(|req| req.producer.cancelled() || req.producer.state().consumer_left())
        {
            if let Some(req) = self
                .cores
                .get_mut(id)
                .and_then(Option::as_mut)
                .and_then(|live| live.req.as_mut())
            {
                req.parked = None;
                req.next = None;
                req.finish_between_passes();
            }
            self.leave_place(id).await;
            return;
        }
        let (next, parked) = {
            let Some(req) = self
                .cores
                .get_mut(id)
                .and_then(Option::as_mut)
                .and_then(|live| live.req.as_mut())
            else {
                return;
            };
            req.resumed(draining);
            (req.next.is_some(), req.parked.is_some())
        };
        if next {
            // C1a round 3b run 3b: the next pass starts where the old core is GONE. Over a core
            // that still drains (the release's "wait") the old one is not gone - it keeps its
            // claims and its `BDONE` - so the whole request side MOVES to a new core exactly as
            // `finish`'s drain path does, and starting a pass on the draining id would release the
            // old core's claims while its slot is still owed a `BDONE`.
            // A defensive mirror of `finish`'s drain path, and unreachable today: a core only
            // drains after a release entered with THIS request's own cancel set
            // (`session/batch_release.rs` 44-48, 84-97), and `encoded` ends a cancelled request
            // first, before any resume reaches here.
            if draining {
                if let Some(req) = self
                    .cores
                    .get_mut(id)
                    .and_then(Option::as_mut)
                    .and_then(|live| live.req.take())
                {
                    self.move_next_pass(req).await;
                }
                return;
            }
            self.start_next_pass(id).await;
            return;
        }
        if parked {
            return;
        }
        if let Some(req) = self
            .cores
            .get_mut(id)
            .and_then(Option::as_mut)
            .and_then(|live| live.req.as_mut())
        {
            req.producer.end();
        }
        self.leave_place(id).await;
    }

    /// A request side that ended between passes leaves its place (C1a round 3b): over a
    /// finished core the place goes at once and the next queued solo request may have the
    /// engine; over one still draining only the request side goes, and the core keeps its claims
    /// to its own `BDONE` (`finish`'s drain path).
    async fn leave_place(&mut self, id: usize) {
        if self
            .cores
            .get(id)
            .and_then(Option::as_ref)
            .is_some_and(|live| live.core.finished())
        {
            self.drop_core(id);
            self.pump_solo().await;
        } else if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
            live.req = None;
        }
    }

    /// The `End`: the sink's last text, then the request's end on its own stream - and the engine
    /// has released the request, so [`Producer::end`](crate::generate::Producer::end) goes
    /// whatever ended it. The core STAYS: its `finally` still reads lines - but from `LE1b` r1c
    /// F1 on, the request's next step is decided HERE, at the pass's END, not at the old core's
    /// `finished()`: Python's `gen.close()` returns from the batch release at "wait"
    /// (`basalt @ 0db0a4faa, serve/engine/process.py` P1214-P1265) and the pass loop goes on
    /// while the slot drains in the background. A core that lost its request side keeps stepping
    /// to `finished()`: it delivers nothing, keeps its claims to the last (its `BDONE` still
    /// routes to it and frees the slot), and [`Task::step`] drops it when it is done.
    pub(super) async fn finish(&mut self, id: usize, end: End) {
        let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) else {
            return;
        };
        // The drain of a request whose reply is already over: nothing to deliver.
        let Some(req) = live.req.as_mut() else {
            return;
        };
        req.bound = Bound::Over;
        // A stalled stream already said its last word (the `TimedOut`); the core's drain may
        // still see the engine's own end, and that is the second terminal event the producer
        // would refuse anyway - here it is simply nothing.
        if req.stalled {
            return;
        }
        match end {
            // IR-1/2/9 r2: `basalt @ 0db0a4faa, serve/service.py 2130-2137` raises
            // `EngineError` when a pass's DONE says "error" or "room" - the request ends with
            // the Error terminal, no Done, no sink `finish` and no next pass, whatever pass it
            // is in. Otherwise the pass loop (`LE1b` r1b): the figures join the tally, then the
            // sink's `next_pass` decides - `Some` words go on to the next GEN at once (r1c F1),
            // `None` ends the reply with the ONE Done of the tallied figures.
            End::Done { last } => {
                if let Some(engine_err) = engine_end_error(&last) {
                    // TM9: this DONE is the request's last - the error ends the reply, and
                    // Python's `finally` adds the figures for this ending too
                    // (serve/service.py 2282-2309).
                    req.last_done = Some(last);
                    req.note_ending(None);
                    req.producer.error(engine_err);
                } else {
                    let draining = !live.core.finished();
                    req.pass_done(&last, draining);
                }
            }
            // `LE1b` r1d F3 (stop table S10): the STOP the sink's stop wrote was never
            // acknowledged and the drain's silence kill raised `EngineSilent` out of
            // `gen.close()` - with the client's cancel set Python swallows it
            // (basalt @ 0db0a4faa, serve/service.py L2108-2114) and the reply ends as a
            // cancelled one (L2274-2275).
            End::Error(SessionError::Silent(_)) if req.sink_stop && req.producer.cancelled() => {
                req.next = None;
                req.finish_between_passes();
            }
            // An error ends the request whatever pass it is in.
            End::Error(session_error) => {
                // EU2 step B: a reply the engine sent in a form the wire reader could not read is
                // counted once, here - the one place an `End::Error` becomes the request's error.
                // `req.ending` is spent by `note_ending` below, so a second ending of this request
                // (a death landing on a core whose request already ended) adds nothing.
                let first = !req.ending;
                // TM9: the error ending adds the request's figures before its terminal
                // (serve/service.py 2282-2309's `finally` runs for every ending).
                req.note_ending(None);
                if first {
                    if let SessionError::Engine { message, raw } = &session_error {
                        if message.starts_with(NOT_UNDERSTOOD) {
                            self.not_understood.note_malformed();
                            tracing::warn!(model = %self.model, line = %raw, "engine reply not understood");
                        }
                    }
                }
                req.producer.error(engine_error(&session_error));
            }
        }
        // C1a round 3b: a request that PARKED at this pass's end is waiting for the background
        // encode of its prompt's ids - the producer is NOT ended and the request side does NOT
        // move to another core. Its place stays as it is until `Event::Encoded` resumes it, or a
        // cancel or a leaving ends it (`end_pass_or_drop`'s `CancelledBetween`).
        if live.req.as_ref().is_some_and(|req| req.parked.is_some()) {
            return;
        }
        if live.core.finished() {
            // The drain is over already: a pass that goes on to another one keeps the producer
            // open (the Python's generator yields on, S2236-2270) and starts its next pass in
            // `step`, where this finished core is replaced on its own id.
            if let Some(req) = live.req.as_mut() {
                if req.next.is_none() {
                    req.producer.end();
                }
            }
            return;
        }
        // The END came while the core still drains - the batch release's "wait" (r1c F1),
        // reached ONLY by a client cancel or leave: a SINK stop never sets the cancel flag, so
        // its release waits for the slot's `BDONE` and ends finished (r1c3, P1253-P1257). The
        // request does not wait: a cancelled or left one ends as the cancelled between-passes
        // end, at once; one that wants its next pass MOVES to a new core (the old one keeps
        // the slot's routing until its `BDONE` comes); with nothing waiting the reply is
        // simply over. The detached core steps on to `finished()` and is dropped there.
        let over = {
            let Some(req) = live.req.as_mut() else {
                return;
            };
            if req.next.is_none() {
                // A cancelled reply's end already went in `pass_done` (r1c3); `end` on an
                // already-ended producer is the standing no-op.
                req.producer.end();
                true
            } else if req.producer.cancelled() || req.producer.state().consumer_left() {
                req.next = None;
                req.finish_between_passes();
                true
            } else {
                false
            }
        };
        if over {
            live.req = None;
            return;
        }
        // The pass loop moves on over the drain: the whole request side - sink, producer, tally,
        // the waiting words - goes to a NEW core; the old one keeps its claims.
        let Some(req) = live.req.take() else {
            return;
        };
        self.move_next_pass(req).await;
    }

    /// The next pass starts where the old core is gone: the same construction `start` does, the
    /// per-pass state reset, and the core's start outputs acted on. The old core's claims (its
    /// place in the prompt line, the slot lines, the control lines) are released first - the new
    /// core claims them again with its own writes. On a solo engine the request KEEPS the engine
    /// here: `pump_solo` (the next queued request) is not called until the request's LAST pass
    /// drops its core - Python's loop starts its next `generate` before the queue's next
    /// request ever reaches this engine (S2105-2112, S2236-2270).
    async fn start_next_pass(&mut self, id: usize) {
        // `LE1b` r1c F2: no next pass starts over the engine's EOF - a `generate` that runs once
        // the engine is not alive raises the not-sent `EngineDied` (P2020,2024), and a core's
        // drain ending after the EOF must not write a `GEN` no process will ever read. The
        // request ends as [`Task::end_core`] ends it at the loop's exit.
        if self.ctl_closed {
            self.end_core(id);
            self.pump_solo().await;
            return;
        }
        let Some(spec) = self.cores[id]
            .as_mut()
            .and_then(|live| live.req.as_mut())
            .and_then(|req| req.next.take())
        else {
            return;
        };
        let (core, start) = self.new_core(&spec);
        // The silence clock starts with this pass's run, as at the START (R3b concern 3).
        let first = Now(self.now().0 + self.bounds.first_token);
        if let Some(req) = self
            .cores
            .get_mut(id)
            .and_then(Option::as_mut)
            .and_then(|live| live.req.as_mut())
        {
            req.bound = Bound::First { at: first };
            req.stop_delivered = 0;
            req.sink_stop = false;
            req.stalled = false;
        }
        if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
            live.core = core;
        }
        self.release_claims(id);
        self.act(id, start).await;
    }

    /// The pass's END did not find this core finished (`LE1b` r1c F1, Python's `gen.close()`
    /// returning at the batch release's "wait", P1214-P1265): the whole request side - sink,
    /// producer, tally, the words waiting for the next GEN - moves to a NEW core, and the old
    /// core keeps its claims (the slot's lines and its `BDONE` still route to it) until its own
    /// drain reports `finished()` and [`Task::step`] drops it. The per-pass state resets as in
    /// [`Task::start_next_pass`]; over the engine's EOF no new run is written and the request
    /// ends with the not-sent `Died`, as at the loop's exit (r1c F2). The future is boxed: this
    /// is the loop's one recursion (`act` -> `finish` -> here -> `act`) and an unboxed async
    /// cycle has no finite future (E0733).
    pub(super) fn move_next_pass(
        &mut self,
        mut req: RequestSide,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send + '_>> {
        Box::pin(async move {
            if self.ctl_closed {
                // TM9: the not-sent `Died` over the EOF still adds the figures of the
                // request the engine took (serve/service.py 2282-2309's `finally`).
                req.note_ending(None);
                req.producer.error(EngineError::Died {
                    note: NOT_SENT.to_string(),
                });
                req.producer.end();
                return;
            }
            let Some(spec) = req.next.take() else {
                return;
            };
            let (core, start) = self.new_core(&spec);
            let first = Now(self.now().0 + self.bounds.first_token);
            req.bound = Bound::First { at: first };
            req.stop_delivered = 0;
            req.sink_stop = false;
            req.stalled = false;
            // The old core KEEPS its place and its claims: this request side takes a new one.
            let free = self.cores.iter().position(Option::is_none);
            let id = free.unwrap_or_else(|| {
                self.cores.push(None);
                self.cores.len() - 1
            });
            if let Some(empty) = self.cores.get_mut(id) {
                *empty = Some(Live { core, req: Some(req) });
            }
            self.act(id, start).await;
        })
    }
}
