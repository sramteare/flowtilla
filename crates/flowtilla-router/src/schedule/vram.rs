//! The load path's two waits, which task 12d could not land and task 5e lands
//! with the failure transaction they end in (`docs/plan.md` §6): the bounded wait
//! for the free VRAM a model needs before its engine starts
//! (`Config::min_free_vram_mib`), and the restart tries of a start that exited
//! before its READY line.
//!
//! Rules: R1.3 (a card's free MiB, read through `choice::free_vram`) for the wait,
//! and S1's exception path plus F1 for what a start that used up its tries ends
//! in (`docs/design-rules-scheduling.md` §2, §4).
//!
//! Python: `Service._ensure_loaded` (`serve/service.py` L481-496, L510-527) and
//! `ProcessEngine.restart` (`serve/engine/process.py` L713-740).
//!
//! The Core owns no clock and no thread (`docs/design.md` §4.1), so both waits are
//! deadlines: the driver's `Tick` is what re-reads the machine and what passes the
//! time between the tries.

use std::time::Instant;

use crate::bounds::{MIN_FREE_VRAM_POLL_S, MIN_FREE_VRAM_WAIT_S, RESTART_TRIES, RESTART_WINDOW_S};
use crate::choice;
use crate::core::state::{Core, VramWait};
use crate::core::types::{Card, Effect, ModelId, OpId, Outcome, ReplicaId};

/// The free VRAM of the cards a model would load on: the least free of them, and
/// `None` where no card can be read - "no NVML: never refuse"
/// (`serve/tests/test_server.py` L2954-2958).
///
/// Python: `Service.free_vram_mib` (`serve/service.py` L402-412) reads the model's
/// first GPU; a model on several cards is judged on the least free of them, which
/// is the figure a load has to fit.
#[must_use]
pub(crate) fn free_of(core: &Core, model: ModelId) -> Option<u64> {
    let cards: Vec<Card> = match core.models.get(&model).and_then(|entry| entry.active) {
        Some(placement) => core
            .placements
            .get(&placement)
            .and_then(|placement| placement.cards.clone())
            .map_or_else(Vec::new, |cards| cards.into_iter().collect()),
        None => core
            .models
            .get(&model)
            .and_then(|entry| entry.replicas.first().copied())
            .and_then(|replica| core.replicas.get(&replica))
            .and_then(|replica| replica.cards.clone())
            .map_or_else(Vec::new, |cards| cards.into_iter().collect()),
    };
    let mut least: Option<u64> = None;
    for card in cards {
        if let Some(free) = choice::free_vram(core, card) {
            least = Some(least.map_or(free, |now_least| now_least.min(free)));
        }
    }
    least
}

/// The gate a load passes before its `StartOp` goes out (rule R1.3's sibling,
/// `--min-free-vram-mib`, `serve/service.py` L485-496): `true` when it may start,
/// and `false` when the wait begins - the op stays claimed on the replica and the
/// `StartOp` is held until the reading comes up or the bound runs out.
///
/// A model whose cards cannot be read is never refused (Python's `None`), and so is
/// one the option is off for.
pub(crate) fn gate(
    core: &mut Core,
    model: ModelId,
    replica: ReplicaId,
    op: OpId,
    credit_mib: u64,
    now: Instant,
    effects: &mut Vec<Effect>,
) -> bool {
    let needed = core.config.min_free_vram_mib;
    if needed == 0 {
        return true;
    }
    let Some(free) = free_of(core, model) else {
        return true;
    };
    if free >= needed {
        return true;
    }
    let name = core
        .models
        .get(&model)
        .map_or_else(|| model.0.to_string(), |entry| entry.name.clone());
    effects.push(Effect::Log {
        line: format!(
            "{name} waits for {free} of {needed} MiB of free VRAM (min_free_vram_mib), \
             looking again in {} ms",
            MIN_FREE_VRAM_POLL_S.as_millis()
        ),
    });
    let wait = VramWait {
        since: now,
        deadline: now + MIN_FREE_VRAM_WAIT_S,
        next: now + MIN_FREE_VRAM_POLL_S,
        op,
        credit_mib,
    };
    core.vram_wait.insert(replica, wait);
    arm(core, wait.next);
    false
}

/// The bounded wait's turn (rule R1.3's neighbour and F1's refusal,
/// `serve/service.py` L487-495):
/// a waiting load looks at the reading again every `MIN_FREE_VRAM_POLL_S` inside
/// `MIN_FREE_VRAM_WAIT_S`, starts when the reading comes up, and is refused with
/// the Python's `GpuBusy` text once the bound has run out.
///
/// The refusal is F1's: the model's batch is failed with it and the swap goes, so
/// the next request tries again.
pub(crate) fn on_tick(core: &mut Core, now: Instant, effects: &mut Vec<Effect>) {
    let waiting: Vec<(ReplicaId, VramWait)> = core
        .vram_wait
        .iter()
        .filter(|(_, wait)| wait.next <= now)
        .map(|(replica, wait)| (*replica, *wait))
        .collect();
    for (replica, wait) in waiting {
        let Some(model) = core.replicas.get(&replica).map(|entry| entry.model) else {
            core.vram_wait.remove(&replica);
            continue;
        };
        let needed = core.config.min_free_vram_mib;
        let Some(free) = free_of(core, model) else {
            // The reading is gone: nothing is refused (Python's `None`).
            start(core, replica, wait, effects);
            continue;
        };
        if free >= needed {
            start(core, replica, wait, effects);
            continue;
        }
        if now >= wait.deadline {
            core.vram_wait.remove(&replica);
            let name = core
                .models
                .get(&model)
                .map_or_else(|| model.0.to_string(), |entry| entry.name.clone());
            let error = Outcome::GpuBusy {
                message: format!(
                    "the GPU is in use by another program: {free} MiB of VRAM free, the model needs \
                     {needed} (min_free_vram_mib) - it stays unloaded until that is free"
                ),
            };
            effects.push(Effect::Log {
                line: format!("{name} did not load: {error}"),
            });
            give_up(core, replica, model, &error, effects);
            continue;
        }
        // Still short inside the bound: look again at the next poll.
        if let Some(wait) = core.vram_wait.get_mut(&replica) {
            wait.next = (now + MIN_FREE_VRAM_POLL_S).min(wait.deadline);
        }
        arm(core, (now + MIN_FREE_VRAM_POLL_S).min(wait.deadline));
    }
}

/// The wait is over and the reading came up: the held `StartOp` goes out.
fn start(core: &mut Core, replica: ReplicaId, wait: VramWait, effects: &mut Vec<Effect>) {
    core.vram_wait.remove(&replica);
    effects.push(Effect::StartOp {
        op: wait.op,
        replica,
        kind: crate::core::types::OpKind::Load,
        credit_mib: wait.credit_mib,
    });
    // The start the VRAM wait held carries the machine's reserve like any
    // other: the gate let it go, so the note goes out here and not at the
    // held `StartOp`.
    effects.extend(crate::core::transitions::reserve_note(core, replica, false));
}

/// The bound ran out: the load is refused, which is F1's transaction, and the op
/// the swap claimed goes with it.
fn give_up(core: &mut Core, replica: ReplicaId, model: ModelId, error: &Outcome, effects: &mut Vec<Effect>) {
    if let Some(op) = core
        .replicas
        .get(&replica)
        .and_then(|entry| crate::core::transitions::replica_op(&entry.state))
    {
        core.ops.remove(&op);
    }
    if let Some(entry) = core.replicas.get_mut(&replica) {
        entry.state = crate::core::types::ReplicaState::Cold;
    }
    super::fail::fail_head(core, model, error, effects);
    core.swap = None;
}

/// Keep the earlier of two deadlines (`docs/design.md` §4.1: `next_deadline` is
/// the actor's promise of the next `Tick`).
fn arm(core: &mut Core, at: Instant) {
    core.next_deadline = Some(core.next_deadline.map_or(at, |now_at| now_at.min(at)));
}

/// The next restart try of a replica (rule S1's exception path's neighbour): its
/// new count and the instant its window opened, or `None` where the tries are used
/// up (`RESTART_TRIES` starts inside `RESTART_WINDOW_S`, so the last one is not
/// retried). A count whose window has run out starts again.
#[must_use]
pub(crate) fn next_try(core: &Core, replica: ReplicaId, now: Instant) -> Option<(u32, Instant)> {
    let (used, opened) = match core.restarts.get(&replica) {
        Some(restart) if now.saturating_duration_since(restart.at) < RESTART_WINDOW_S => (restart.tries, restart.at),
        Some(_) | None => (0, now),
    };
    let tries = used + 1;
    (tries < RESTART_TRIES).then_some((tries, opened))
}
