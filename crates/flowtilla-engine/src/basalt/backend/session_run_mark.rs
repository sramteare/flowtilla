//! The board snapshot a session core wakes on (split out of [`session_run`](super::session_run)
//! by the 400-line rule): the task's `settle` re-reads it after every step and, only when it
//! moved, gives every live core an `Input::BoardChanged` - the Rust form of Python's
//! `slot_cv.notify_all()` on a board move (P1368, P1739, P1250, P1858).

use crate::basalt::session::SlotBoard;

/// The board figures a waiter wakes on: any move of them is one of Python's `slot_cv.notify_all()`
/// calls (P1368, P1739, P1250, P1858) - here an `Input::BoardChanged` to every core.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Mark {
    busy: Vec<bool>,
    held: Vec<i64>,
    epoch: Vec<i64>,
    waiting: i64,
    admitting: i64,
    ctl_free: bool,
    ctl_epoch: i64,
    ends: u64,
    waiters: usize,
    queue: usize,
    room: bool,
}

impl Mark {
    /// The snapshot of the board right now: every figure the shared `slot_cv` covers.
    pub(super) fn of(board: &SlotBoard) -> Self {
        Self {
            busy: board.busy.clone(),
            held: board.held.clone(),
            epoch: board.epoch.clone(),
            waiting: board.waiting,
            admitting: board.admitting,
            ctl_free: board.ctl_free,
            ctl_epoch: board.ctl_epoch,
            ends: board.slot_ends,
            waiters: board.wait_lens.len(),
            queue: board.admission.len(),
            room: board.admission.room_empty(),
        }
    }
}
