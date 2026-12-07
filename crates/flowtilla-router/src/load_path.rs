//! The load path: restart tries, min-free-VRAM wait, boot-error replay and the
//! re-applied VRAM reserve (`docs/plan.md` §6, task 12d).

use std::time::Instant;

use crate::core::state::Core;
use crate::core::types::Effect;
use crate::schedule::fail;

/// Something asked for a process to be ended. Only the actor kills
/// (design.md §4.1), so the router's whole answer is one [`Effect::Kill`] for
/// that pid and no book of its own moves: the load path never marks a replica
/// gone, fails a turn or arms a deadline - that is the actor's `ProcessExited`
/// report coming back, and whether the engine is restarted on its place or left
/// to the next request is decided then (the restart, the boot-error replay and
/// the re-applied reserve need a Core field this task does not own; reported).
///
/// design.md §4.1: "Ops and commands are handled synchronously ... the core
/// emits effects; only the actor kills."
///
/// Owned by task 12d (`docs/plan.md` §6).
pub fn on_kill_requested(_core: &mut Core, pid: u32, _now: Instant) -> Vec<Effect> {
    // The request to end a process is the actor's word, not a state change of
    // the core's: it answers with the one effect that means "end this process"
    // - the one door, [`fail::kill`] (task A5) - and keeps every book (the
    // replica's pid, generation, `Resident` state, `current`, `residents`)
    // exactly where they were. `now` bounds nothing here, so it arms no
    // deadline.
    let mut effects = Vec::new();
    fail::kill(&mut effects, pid);
    effects
}
