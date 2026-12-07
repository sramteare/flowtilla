//! The event match: dispatching each `Event` to the transition tables
//! (`docs/plan.md` §6, task I-A).
//!
//! One match over [`Event`]; every arm hands the event to the feature module
//! that owns its rule and returns that module's effects. The core itself decides
//! nothing here: the rules live in `crate::schedule`, `crate::holds`,
//! `crate::choice`, `crate::park`, `crate::sleep`, `crate::registry`,
//! `crate::views`, `crate::placements` and `crate::load_path`. After the match
//! the invariants run in a debug or test build, so a broken state is caught
//! where it happened.

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::{Effect, Event};

impl Core {
    /// One event in, the effects it needs out (`docs/design.md` §4.1).
    ///
    /// The core is synchronous and owns no clock: `now` is the actor's idea of
    /// the time, and every deadline the core sets is measured from it.
    ///
    /// # Panics
    ///
    /// In a debug or test build, when [`crate::core::invariants::check`] finds
    /// a broken state after the event (`docs/design.md` §4.7).
    pub fn handle(&mut self, ev: Event, now: Instant) -> Vec<Effect> {
        let effects = match ev {
            Event::Join(join) => crate::schedule::on_join(self, &join, now),
            Event::Leave(turn) => crate::schedule::on_leave(self, turn, now),
            Event::Unsubmitted(turn) => crate::schedule::on_unsubmitted(self, turn, now),
            Event::Preload(model) => crate::schedule::on_preload(self, model, now),
            Event::Load(model) => crate::placements::on_load(self, model, now),
            Event::Unload(unload) => crate::schedule::on_unload(self, unload, now),
            Event::Reserve(reserve) => crate::holds::on_reserve(self, &reserve, now),
            Event::Release(release) => crate::holds::on_release(self, &release, now),
            Event::SleepControl(control) => crate::sleep::on_sleep_control(self, control, now),
            Event::Stop => crate::schedule::on_stop(self, now),
            Event::Views(views) => crate::views::on_views(self, views, now),
            Event::Spawned {
                replica,
                generation,
                pid,
            } => crate::registry::on_spawned(self, replica, generation, pid, now),
            Event::OpDone { op, result } => crate::schedule::on_op_done(self, op, result, now),
            Event::RequestEnded { turn, .. } => crate::schedule::on_request_ended(self, turn, now),
            Event::ProcessExited { pid, generation } => crate::park::on_process_exited(self, pid, generation, now),
            Event::KillRequested { pid } => crate::load_path::on_kill_requested(self, pid, now),
            Event::Hw(ref snapshot) => crate::choice::on_snapshot(self, snapshot, now),
            Event::Tick => crate::schedule::on_tick(self, now),
        };
        #[cfg(any(debug_assertions, test))]
        if let Err(violation) = crate::core::invariants::check(self) {
            panic!("the router's state broke an invariant after the event: {violation:?}");
        }
        effects
    }
}
