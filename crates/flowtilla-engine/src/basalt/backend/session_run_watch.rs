//! The stop watch over the shared [`GenState`](crate::generate::GenState)s: the cancel a
//! consumer raises reaches its core as [`Input::Cancel`] and the request that dropped its
//! `GenStream` reaches it as [`Input::ConsumerLeft`], at once - the task waits on every live
//! request's [`stopped_notify`](crate::generate::GenState::stopped_notify) instead of polling
//! it. The wait itself is [`stop_wake`](super::session_run::stop_wake).
//!
//! Python: the cancel `Event` is polled within 0.5 s on the quiet polls (P2073, P1101-1106,
//! P1764-1766) and `chunks.close()` raises at the generator's current yield
//! (`serve/handler.py` L1108) - the LA3 cores take the two as the `Cancel` and `ConsumerLeft`
//! inputs and act exactly where the Python would, so the only thing the glue owes them is
//! delivery, and delivery is "now" here rather than "within the poll".

use crate::basalt::session::Input;
use crate::generate::{FinishReason, STOP_CANCEL, STOP_LEFT};

use super::session_run::Task;

impl Task {
    /// A live core whose sink asked to stop the engine (`sink_stop`, raised in `act`) whose
    /// `Input::Cancel` is not delivered yet: no shared bit was set, so no `stop_wake` notice
    /// exists - the run loop asks here and delivers via [`deliver_stops`](Self::deliver_stops).
    pub(super) fn sink_stop_due(&self) -> bool {
        self.cores
            .iter()
            .flatten()
            .filter_map(|live| live.req.as_ref())
            .any(|req| req.sink_stop && req.stop_delivered & STOP_CANCEL == 0)
    }

    /// Hand every stop that reached a request since the last look to its core: the live
    /// cores get their `Input`s once each (the cancel first when both came), and a queued
    /// solo request - which never reached the engine - ends the way the take loop's cancel
    /// ends a batched one: a `Done` over nothing (P1373-1374's `return False`), no core,
    /// and its place in the solo line is given back.
    pub(super) async fn deliver_stops(&mut self) {
        let mut deliver: Vec<(usize, Input, u8)> = Vec::new();
        for id in self.live() {
            let Some(req) = self
                .cores
                .get(id)
                .and_then(Option::as_ref)
                .and_then(|live| live.req.as_ref())
            else {
                // A core whose request side is gone (`LE1b` r1c F1) owes no stop: it delivers
                // nothing anymore, and its drain ends on the engine's own lines.
                continue;
            };
            // The leaving subsumes the cancel: one `close()` after a cancel raises at the
            // current yield, and the core's `ConsumerLeft` arm is the stronger of the two -
            // a delivered leaving needs no `Input::Cancel` after it. A request that raised
            // no stop at all is not looked at again. The sink's own stop (`sink_stop`) is
            // handled as a cancel here, but it lives in the task, not in the `GenState`: the
            // outside watch `undelivered` (session_run.rs) does not see it and needs no
            // change - the run loop calls this delivery after the `act` that raised it.
            let inputs: Vec<(u8, Input)> = if req.producer.state().consumer_left() {
                vec![(STOP_CANCEL | STOP_LEFT, Input::ConsumerLeft)]
            } else if req.producer.cancelled() {
                vec![(STOP_CANCEL, Input::Cancel)]
            } else if req.sink_stop {
                // The sink's stop is Python's `gen.close()` landing on the stream's yield
                // (`LE1b` r1c2, S2105-2112): the `finally` runs - so the cancel `BSTOP` goes
                // first (P1765, what a stop the poll happens to read sends) and the close
                // follows: the batch core releases its slot through the "wait" while the
                // engine's `BDONE` is still pending, the solo core enters its drain. A `Cancel`
                // alone would have the pass wait for the engine's own end and never reach the
                // release.
                vec![(STOP_CANCEL, Input::Cancel), (STOP_LEFT, Input::ConsumerLeft)]
            } else {
                continue;
            };
            for (bit, input) in inputs {
                if req.stop_delivered & bit != bit {
                    deliver.push((id, input, bit));
                }
            }
        }
        // A stop on a queued request cannot reach a core: the request was never sent.
        let mut index = 0;
        while index < self.solo_q.len() {
            if self.solo_q[index].producer.cancelled() {
                if let Some(request) = self.solo_q.remove(index) {
                    request.producer.done_simple(FinishReason::Stop);
                    request.producer.end();
                }
            } else {
                index += 1;
            }
        }
        // Mark everything delivered before the first step: a step can end its core and hand
        // the id to a new one, and that new core must not inherit the old one's delivery.
        for (id, _, bit) in &deliver {
            if let Some(req) = self
                .cores
                .get_mut(*id)
                .and_then(Option::as_mut)
                .and_then(|live| live.req.as_mut())
            {
                req.stop_delivered |= *bit;
            }
        }
        for (id, input, _) in deliver {
            self.step(id, input).await;
        }
        // A queued solo request may now own the free control lines.
        self.pump_solo().await;
    }
}
