//! The silence bounds over the live requests (R3b concern 3, the integrator's rule at
//! `docs/followups.md:102`): a run that stays silent past its bound loses its stream to a
//! `TimedOut` and its core gets the `Input::ConsumerLeft` - the same `close()` a leaving
//! consumer is, so the core STOPs and drains exactly as its phase says (`solo.rs:209` into
//! the `finally` P2133, `batch_slot.rs:140` into the slot release P1849-1862).
//!
//! The waiting itself is the task's clock: the bound lives in
//! [`RequestSide::bound`](super::session_run::RequestSide), [`Task::wake`](super::session_run_steps::Task::wake)
//! sleeps to its deadline like to a core's own, and
//! [`Task::tick`](super::session_run_steps::Task::tick) rings it. Nothing here runs while a
//! request receives tokens: an output pushes the deadline forward
//! ([`session_run_steps`](super::session_run_steps)), and an ended run has no bound at all.

use crate::basalt::session::Input;
use crate::generate::{STOP_CANCEL, STOP_LEFT};
use crate::outcome::EngineError;

use super::session_run::{Bound, Task};

impl Task {
    /// The bound of request `id` ran out. The stream ends with the bound's own `op` and
    /// seconds - `"first_token"` for the wait that never saw a token, `"stream"` for a gap
    /// in a run that speaks, the words the `openai_child` path already uses
    /// (`openai_child/stream.rs:792, 810`) - and the core is left as a consumer leaving
    /// leaves it, its `stop_delivered` marking that no further stop delivery is owed.
    pub(super) async fn stall(&mut self, id: usize) {
        let Some(req) = self
            .cores
            .get_mut(id)
            .and_then(Option::as_mut)
            .and_then(|live| live.req.as_mut())
        else {
            // A core whose request side is gone (`LE1b` r1c F1) runs no bound: its consumer
            // heard the last word already.
            return;
        };
        let (op, after) = match &req.bound {
            Bound::First { .. } => ("first_token", self.bounds.first_token),
            Bound::Stall { .. } => ("stream", self.bounds.stall),
            Bound::Over => return,
        };
        req.bound = Bound::Over;
        req.stalled = true;
        req.stop_delivered |= STOP_CANCEL | STOP_LEFT;
        // TM9: the stalled stream is an ending of the request the engine took - Python's
        // `finally` adds the figures for it (serve/service.py 2282-2309).
        req.note_ending(None);
        req.producer.error(EngineError::TimedOut {
            op,
            after_s: after.as_secs(),
        });
        req.producer.end();
        self.step(id, Input::ConsumerLeft).await;
    }
}
