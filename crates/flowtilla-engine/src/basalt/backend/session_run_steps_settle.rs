//! What one event settles (the [`Task`] of [`session_run`](super::session_run), split from
//! [`session_run_steps`](super::session_run_steps) by the 400-line rule): the control lines their
//! holder had not read, the held-prompt line and the board every waiter looks at again.
//!
//! The routing is the Python's, line for line: `_control` under the `self.ctl` lock (P1070-1164),
//! `prompt_lock` for the held-prompt answers (P1885) and `slot_thread` for a slot's queue
//! (P2000-2007, P1749).

use crate::basalt::session::Input;
use crate::basalt::wire::EngineLine;

use super::session_run::{Task, SETTLE_ROUNDS};
use super::session_run_mark::Mark;

impl Task {
    /// Whether this core reads a slot queue: it is the `slot_thread` of at least one slot
    /// (`slot_owner`, P2000-2007), so its stream reads that slot's `self.slot_q[slot]`
    /// (P1749) and its EOF comes from that queue's `None` (P574-583), not the control EOF.
    pub(super) fn reads_slot(&self, id: usize) -> bool {
        self.slot_owner.contains(&Some(id))
    }

    /// The next core waiting for a held-prompt reply, forgetting the ones that went away.
    pub(super) fn next_prompt(&mut self) -> Option<usize> {
        while let Some(id) = self.prompt_q.pop_front() {
            if self.cores.get(id).and_then(Option::as_ref).is_some() {
                return Some(id);
            }
        }
        None
    }

    /// The control lines go to their holder and nowhere else (`_control` reads `self.lines` under
    /// the `self.ctl` lock, P1070-1164); a line that came while nobody held them waits for the
    /// next holder, exactly as it waits in `self.lines`. On a solo engine the holder is the one
    /// live core: the inline solo path (P2034-2163) reads the single queue with the engine doing
    /// one request at a time, so there is no `self.ctl` hand-off to model.
    async fn drain_ctl(&mut self) {
        while let Some(id) = self.ctl_holder() {
            let Some(text) = self.pending_ctl.pop_front() else {
                break;
            };
            self.step(id, Input::Ctl(EngineLine::parse(&text))).await;
        }
    }

    /// Whose the control lines are this moment: the board's holder on a batched engine, the
    /// single live core on a solo one.
    fn ctl_holder(&self) -> Option<usize> {
        if self.solo {
            self.live().first().copied()
        } else {
            self.ctl_owner
        }
    }

    /// What one event may have unlocked: the control lines their holder has not read yet, and the
    /// board's `notify_all()` - every move of the shared board is looked at by every core (the
    /// free-slot wait P1622, the room wait P1711 and the line-taking loop P1355). Both can move
    /// the other, so they run until the world stands still.
    pub(super) async fn settle(&mut self) {
        for _ in 0..SETTLE_ROUNDS {
            self.drain_ctl().await;
            if Mark::of(&self.board) == self.marker {
                break;
            }
            self.marker = Mark::of(&self.board);
            for id in self.live() {
                self.step(id, Input::BoardChanged).await;
            }
        }
    }
}
