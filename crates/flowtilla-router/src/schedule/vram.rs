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

/// The free VRAM of the cards `replica` would load on: the least free of them,
/// and `None` where no card can be read - "no NVML: never refuse"
/// (`serve/tests/test_server.py` L2954-2958).
///
/// Python: `Service.free_vram_mib` (`serve/service.py` L402-412) reads the
/// model's GPUs; a model on several cards is judged on the least free of them,
/// which is the figure a load has to fit. The replica is judged on the cards IT
/// loads on - the active placement's where the model has one, its OWN cards where
/// it does not (P1: a pool's replicas are the engines of their own cards; the
/// review's item 7: reading the model's FIRST replica's cards for every replica
/// gated a pool replica on card 1 on card 0's reading).
#[must_use]
pub(crate) fn free_of(core: &Core, model: ModelId, replica: ReplicaId) -> Option<u64> {
    let cards: Vec<Card> = match core.models.get(&model).and_then(|entry| entry.active) {
        Some(placement) => core
            .placements
            .get(&placement)
            .and_then(|placement| placement.cards.clone())
            .map_or_else(Vec::new, |cards| cards.into_iter().collect()),
        None => core
            .replicas
            .get(&replica)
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
    let Some(free) = free_of(core, model, replica) else {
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
    arm(core, now, wait.next);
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
///
/// The loop works on a SNAPSHOT of the waits that fall due. `give_up` ends the
/// model's load (`fail::release` drops every wait of that model's replicas), so
/// a sibling replica's copy in the snapshot could in principle outlive its wait.
/// It cannot here: a pool's replicas load one at a time (`swap::start_loading`,
/// then `finish_swap` starts the next), so a model has at most one wait, and
/// `release` removes only the failed model's own.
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
        let Some(free) = free_of(core, model, replica) else {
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
                engine_refused: false,
                message: format!(
                    "the GPU is in use by another program: {free} MiB of VRAM free, the model needs \
                     {needed} (min_free_vram_mib) - it stays unloaded until that is free"
                ),
            };
            effects.push(Effect::Log {
                line: format!("{name} did not load: {error}"),
            });
            give_up(core, model, &error, now, effects);
            continue;
        }
        // Still short inside the bound: look again at the next poll.
        if let Some(wait) = core.vram_wait.get_mut(&replica) {
            wait.next = (now + MIN_FREE_VRAM_POLL_S).min(wait.deadline);
        }
        arm(core, now, (now + MIN_FREE_VRAM_POLL_S).min(wait.deadline));
    }
    // A wait whose poll is not due yet is still owed its Tick. While the queue
    // holds its turn the queue's beat keeps ticking, but a wait outlives its
    // turn (see `arm`): with an empty queue a Tick that came for another
    // reason would otherwise leave the poll unarmed, and the wait's bound would
    // never run.
    if let Some(next) = core.vram_wait.values().map(|wait| wait.next).min() {
        arm(core, now, next);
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
    // other: the gate let it go, so the note and its `ApplyVramReserve`
    // effect go out here and not at the held `StartOp`.
    effects.extend(crate::core::transitions::reserve_effects(core, replica, false));
}

/// The bound ran out: the load is refused, which is F1's transaction. The one
/// owner of it runs it (the review's item 7): every replica the swap claimed is
/// released - not only the gated one, and not leaving a sibling claimed with
/// nothing in the books for it - the wakes the claim took go back to the cache
/// books with their MiB (R3.3), F7's cleanup ends the placement the load tried,
/// the head's batch is failed once with the refusal, and the swap is cleared
/// only if it is that swap (a stale wait must not clear another model's swap).
fn give_up(core: &mut Core, model: ModelId, error: &Outcome, now: Instant, effects: &mut Vec<Effect>) {
    super::fail::fail_end(core, model, error, now, effects);
}

/// Keep the earlier of two FUTURE deadlines (`docs/design.md` §4.1:
/// `next_deadline` is the actor's promise of the next `Tick`), and replace one
/// that has already passed.
///
/// A plain `min` is not safe here (TM10b-2a H1, round 5): a wait outlives its
/// turn. `on_leave` and `on_unsubmitted` drop a queued turn (its client went
/// away) without touching `vram_wait`, so the wait can stand with an EMPTY
/// queue, where `beat` returns at once. The actor's park rule
/// (`actor/core_task.rs`) keeps a passed deadline while a wait is pending, so a
/// Tick always comes; but the poll's own `Tick` leaves `next_deadline` at the
/// instant that just fired, a plain `min` with the next poll would keep that
/// passed instant, and the actor would run the same Tick again at once until the
/// poll fell due (a spin). Replacing a passed deadline leaves the poll armed
/// strictly ahead (`a_pending_vram_wait_never_leaves_a_passed_deadline_after_a_tick`).
fn arm(core: &mut Core, now: Instant, at: Instant) {
    core.next_deadline = Some(match core.next_deadline {
        Some(armed) if armed > now => armed.min(at),
        _ => at,
    });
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
