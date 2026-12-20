//! The stop watch over the shared [`GenState`](crate::generate::GenState)s: the cancel a
//! consumer raises reaches its core as [`Input::Cancel`] and the request that dropped its
//! `GenStream` reaches it as [`Input::Cancel`] then [`Input::ConsumerLeft`] (Python's
//! disconnect is `cancel.set()` then `close()`, handler.py 376-385, 1128-1130), at once - the
//! task waits on every live
//! request's [`stopped_notify`](crate::generate::GenState::stopped_notify) instead of polling
//! it. The wait itself is [`stop_wake`](super::session_run::stop_wake).
//!
//! Python: the cancel `Event` is polled within 0.5 s on the quiet polls (P2073, P1101-1106,
//! P1764-1766) and `chunks.close()` raises at the generator's current yield
//! (`serve/handler.py` L1108) - the LA3 cores take the two as the `Cancel` and `ConsumerLeft`
//! inputs and act exactly where the Python would, so the only thing the glue owes them is
//! delivery, and delivery is "now" here rather than "within the poll".

use std::sync::Arc;

use crate::basalt::session::Input;
use crate::generate::{FinishReason, GenState, STOP_CANCEL, STOP_LEFT, STOP_SOON};

use super::session_run::{unlink_resolved, Bound, Task};

impl Task {
    /// A live core whose sink asked to stop the engine (`sink_stop`, raised in `act`) whose
    /// `Input::ConsumerLeft` is not delivered yet (r1c3: the sink's stop is the close, not a
    /// cancel, so it is the `STOP_LEFT` bit that says so): no shared bit was set, so no
    /// `stop_wake` notice exists - the run loop asks here and delivers via
    /// [`deliver_stops`](Self::deliver_stops).
    pub(super) fn sink_stop_due(&self) -> bool {
        self.cores
            .iter()
            .flatten()
            .filter_map(|live| live.req.as_ref())
            .any(|req| {
                (req.stops.hard && req.stop_delivered & STOP_LEFT == 0)
                    || (req.stops.soft && req.stop_delivered & STOP_SOON == 0)
            })
    }

    /// Whether the live core at `id` still serves the request whose shared state is `state`.
    pub(super) fn holds_request(&self, id: usize, state: &Arc<GenState>) -> bool {
        self.cores
            .get(id)
            .and_then(Option::as_ref)
            .and_then(|live| live.req.as_ref())
            .is_some_and(|req| Arc::ptr_eq(req.producer.state(), state))
    }

    /// Hand every stop that reached a request since the last look to its core: the live
    /// cores get their `Input`s once each (the cancel first when both came), and a queued
    /// solo request - which never reached the engine - ends the way the take loop's cancel
    /// ends a batched one: a `Done` over nothing (P1373-1374's `return False`), no core,
    /// and its place in the solo line is given back.
    pub(super) async fn deliver_stops(&mut self) {
        let mut deliver: Vec<(usize, Input, u8, Arc<GenState>)> = Vec::new();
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
            // The hang-up is a cancel TOO (`LE1b` r1c4, M1): Python's client watch does
            // `cancel.set()` on the disconnect (handler.py 376-385) and a write error does
            // `cancel.set(); chunks.close()` (handler.py 1128-1130) - the generator closes
            // WITH the cancel flag set, so the batch release takes the `now + wait_s` path
            // (P1253-P1257) and frees the slot `cancelled=True` (P1248). The pair goes to the
            // core in Python's order - `Cancel` first, then `ConsumerLeft` - each only while
            // its bit is undelivered, so a sink stop's earlier `ConsumerLeft` is followed by
            // the `Cancel` alone. A request that raised no stop at all is not looked at again.
            // The sink's own stop (`sink_stop`) lives in the task, not in the `GenState`: the
            // outside watch `undelivered` (session_run.rs) does not see it and needs no change
            // - the run loop calls this delivery after the `act` that raised it.
            let inputs: Vec<(u8, Input)> = if req.producer.state().consumer_left() {
                vec![(STOP_CANCEL, Input::Cancel), (STOP_LEFT, Input::ConsumerLeft)]
            } else if req.producer.cancelled() {
                // A client cancel that also found the sink's stop set closes the generator
                // too - with the cancel FLAG set, which is exactly Python's `else` branch:
                // the release takes the `now + wait_s` bound (P1253-P1257).
                if req.stops.hard {
                    vec![(STOP_CANCEL, Input::Cancel), (STOP_LEFT, Input::ConsumerLeft)]
                } else {
                    vec![(STOP_CANCEL, Input::Cancel)]
                }
            } else if req.stops.hard {
                // `LE1b` r1c3 (review H1): a stop string or an EndPass `break` is the
                // generator's `close()` at the current yield - NEVER a cancel. The client's
                // `cancel` flag stays down, so the batch release WAITS for the slot's `BDONE`
                // unbounded and frees the slot on it (`_release_slot_when_done`'s drain of
                // P1253-P1255, `if cancel is not None and not cancel.is_set():
                // drain(float("inf"), stop_ev=cancel)` - only a client cancel arriving
                // meanwhile cuts it short to the "wait"); the solo run gets the finally's ONE
                // `STOP` (P1827-P1829), not a cancel-poll one on top; and the flag staying
                // down keeps a later `cancel()` deliverable (`undelivered` checks the
                // `STOP_CANCEL` bit). r1c2 delivered a `Cancel` first here - wrong on all
                // three counts.
                vec![(STOP_LEFT, Input::ConsumerLeft)]
            } else if req.stops.soft {
                // P4.10 soft stop alone: `StopSoon` once per pass (the bit
                // below), never Cancel/ConsumerLeft. When a hard stop or a
                // cancel also applies, the branches above already end the
                // pass, so the soft one is skipped: it would be redundant
                // and the hard inputs are the ones the release reads.
                vec![(STOP_SOON, Input::StopSoon)]
            } else {
                continue;
            };
            for (bit, input) in inputs {
                if req.stop_delivered & bit != bit {
                    deliver.push((id, input, bit, Arc::clone(req.producer.state())));
                }
            }
        }
        // A stop on a queued request cannot reach a core: the request was never sent.
        let mut index = 0;
        while index < self.solo_q.len() {
            if self.solo_q[index].producer.cancelled() {
                if let Some(request) = self.solo_q.remove(index) {
                    // Fix 1: a queued resolved media request's combined file
                    // goes with the cancelled one - no core ever takes it
                    // (service.py 1481-1485's unlink).
                    unlink_resolved(request.embeddings.as_ref());
                    request.producer.done_simple(FinishReason::Stop);
                    request.producer.end();
                }
            } else {
                index += 1;
            }
        }
        // Mark everything delivered before the first step: a step can end its core and hand
        // the id to a new one, and that new core must not inherit the old one's delivery.
        for (id, _, bit, _) in &deliver {
            if let Some(req) = self
                .cores
                .get_mut(*id)
                .and_then(Option::as_mut)
                .and_then(|live| live.req.as_mut())
            {
                req.stop_delivered |= *bit;
                // A hard stop or a cancel/close delivering instead of the soft
                // stop retires the soft ask too: the soft branch was skipped,
                // so `STOP_SOON` must be marked delivered or `sink_stop_due`
                // would report it forever.
                if req.stops.soft && *bit != STOP_SOON {
                    req.stop_delivered |= STOP_SOON;
                }
                // `LE1b` r1d F1 (stop table B20/S21): the sink's stop is `gen.close()`, and from
                // here Python waits for the STOPped run's end bounded ONLY by the engine silence
                // (basalt @ 0db0a4faa, serve/engine/process.py L1218-1226 batched, L2141-2156
                // solo); Flowtilla's own stall bound is over - the core's drain deadline is the
                // bound now.
                if *bit == STOP_LEFT && req.stops.hard {
                    req.bound = Bound::Over;
                }
            }
        }
        // Each input goes to the request it was queued for, never to whoever holds the id now
        // (`LE1b` r1c4c, review M1): a hang-up queues TWO inputs for one id, and the first
        // (`Cancel`) can end a solo core outright - `end_pass_or_drop` drops it and
        // `pump_solo` starts the next queued request on the same id; the queued
        // `ConsumerLeft` must not reach that new, unrelated request. A core whose request side
        // was detached meanwhile gets it no more either - Python's `close()` on a generator that
        // already finished is a no-op.
        for (id, input, _, state) in deliver {
            if self.holds_request(id, &state) {
                self.step(id, input).await;
            }
        }
        // A queued solo request may now own the free control lines.
        self.pump_solo().await;
    }
}
