//! The clock half of the [`session_run_steps`](super::session_run_steps) step module, split from
//! it by the 400-line rule: when the cores' `Tick`s and the silence bounds fire, and when the task
//! must next wake to look.

use std::time::Duration;

use crate::basalt::session::Input;

use super::session_run::Task;

impl Task {
    /// The cores whose wake came: a silence window, a heartbeat, a slot or room wait
    /// (`Core::deadline()`, invariant 5) - and the requests whose SILENCE BOUND ran out
    /// (R3b concern 3), which come first: a request the bound ends is no longer waiting.
    pub(in crate::basalt::backend) async fn tick(&mut self) {
        let now = self.now();
        let fired: Vec<usize> = (0..self.cores.len())
            .filter(|&id| {
                self.cores
                    .get(id)
                    .and_then(Option::as_ref)
                    .and_then(|live| live.req.as_ref())
                    .and_then(|req| req.bound.deadline())
                    .is_some_and(|deadline| now >= deadline)
            })
            .collect();
        for id in fired {
            self.stall(id).await;
        }
        for id in 0..self.cores.len() {
            let due = self
                .cores
                .get(id)
                .and_then(Option::as_ref)
                .and_then(|live| live.core.deadline())
                .is_some_and(|deadline| self.now() >= deadline);
            if due {
                self.step(id, Input::Tick).await;
            }
        }
    }

    /// When the soonest core must see its `Tick`, or the soonest silence bound must be
    /// checked; `None` when nothing watches a clock.
    pub(in crate::basalt::backend) fn wake(&self) -> Option<Duration> {
        let now = self.now();
        let earliest = self
            .cores
            .iter()
            .flatten()
            .filter_map(|live| {
                live.core
                    .deadline()
                    .into_iter()
                    .chain(live.req.as_ref().and_then(|req| req.bound.deadline()))
                    .min()
            })
            .min()?;
        Some(earliest.0.saturating_sub(now.0))
    }
}
