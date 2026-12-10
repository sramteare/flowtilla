//! The pass loop of one request (`LE1b` r1b, the [`Task`] of
//! [`session_run`](super::session_run) - the 400-line rule split): where a pass's core is
//! replaced by the next pass's one, and the paths that end a request between its passes.
//!
//! Python runs the passes of a request in ONE generator loop
//! (`basalt @ 0db0a4faa, serve/service.py` 2236-2270 the next pass, 2105-2112 the `finally` that
//! STOPs and drains a pass to its DONE before anything else): the next pass starts where the
//! previous pass's core is gone - its drain read the DONE that ended it - and never before.

use crate::basalt::session::{Core, Now, Output, SessionSpec};

use super::session_run::{Bound, Task};

/// What the drain of a pass's core owes its request: today's drop, the next pass, or the end of
/// a request that was cancelled between its passes.
enum PassEnd {
    Drop,
    Start,
    CancelledBetween,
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
    /// here - today's drop, or the next pass starting on the same id, sink and producer.
    pub(super) async fn end_pass_or_drop(&mut self, id: usize) {
        let action = match self.cores.get(id).and_then(Option::as_ref) {
            Some(live) => match &live.next {
                // A stalled stream already said its last word (the `TimedOut`): no next pass.
                Some(_) if live.stalled => PassEnd::Drop,
                // A cancel or a leaving raised between the passes ends the request as a
                // cancelled one does today: no second GEN, the Done through the sink's finish.
                Some(_) if live.producer.cancelled() || live.producer.state().consumer_left() => {
                    PassEnd::CancelledBetween
                }
                Some(_) => PassEnd::Start,
                None => PassEnd::Drop,
            },
            None => return,
        };
        match action {
            PassEnd::Drop => {
                self.drop_core(id);
                self.pump_solo().await;
            }
            PassEnd::CancelledBetween => {
                if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
                    live.next = None;
                    live.finish_between_passes();
                }
                self.drop_core(id);
                self.pump_solo().await;
            }
            PassEnd::Start => self.start_next_pass(id).await,
        }
    }

    /// The next pass starts where the old core is gone: the same construction `start` does, the
    /// per-pass state reset, and the core's start outputs acted on. The old core's claims (its
    /// place in the prompt line, the slot lines, the control lines) are released first - the new
    /// core claims them again with its own writes. On a solo engine the request KEEPS the engine
    /// here: `pump_solo` (the next queued request) is not called until the request's LAST pass
    /// drops its core - Python's loop starts its next `generate` before the queue's next
    /// request ever reaches this engine (S2105-2112, S2236-2270).
    async fn start_next_pass(&mut self, id: usize) {
        let Some(spec) = self.cores[id].as_mut().and_then(|live| live.next.take()) else {
            return;
        };
        let (core, start) = self.new_core(&spec);
        // The silence clock starts with this pass's run, as at the START (R3b concern 3).
        let first = Now(self.now().0 + self.bounds.first_token);
        if let Some(live) = self.cores.get_mut(id).and_then(Option::as_mut) {
            live.core = core;
            live.bound = Bound::First { at: first };
            live.stop_delivered = 0;
            live.sink_stop = false;
            live.stalled = false;
        }
        self.release_claims(id);
        self.act(id, start).await;
    }
}
