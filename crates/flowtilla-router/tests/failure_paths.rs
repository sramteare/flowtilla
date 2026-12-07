//! The failure paths of a swap or a load (the review of 041a36c, scheduling):
//! one failure-cleanup owner for everything that ends badly - an op `Err`, a
//! Busy/Unsupported answer, a RAM refusal, a VRAM give-up, a deadline sweep, a
//! worker error - and the shapes the four partial cleanup paths each left behind.
//!
//! Every test here is a probe the review confirmed, with its expected values
//! from the Python (`basalt-card-choice/serve/router.py` at 9cf54085b, cited
//! `L<n>`, and `serve/service.py`) and the rules
//! (`docs/design-rules-scheduling.md` S1/F1/F4/F7/F10/T13). The probes printed
//! state; these tests assert it:
//!
//! - an old whose ending fails stays resident and current and serves, its op
//!   leaves the table, the target's claimed loads are released and the batch is
//!   failed once (S1 step 5, `serve/router.py` L1485-1505; F1);
//! - an unload the engine answers Busy keeps serving: the op leaves, the engine
//!   goes back to the state it serves from, and the next request is granted
//!   (F10, `Service.unload` `serve/service.py` L956-989);
//! - a resident whose engine exited while idle restarts for its request instead
//!   of hanging to the queue deadline (F7; `Service.load` `serve/service.py`
//!   L718-728);
//! - a hold whose queue-deadline turn expires goes `Failed` through the one
//!   setter, and an expired turn takes its pick with it (R2.1; F4's tail,
//!   `serve/router.py` L1313-1314);
//! - with co-resident off the worker never places: a placed model loads on its
//!   first placement (T13; `serve/router.py` L1365-1373, `serve/service.py`
//!   L725-726);
//! - a pool's VRAM give-up releases every replica the swap claimed, judges each
//!   replica on its own cards, and clears the swap only if it is that swap;
//! - a worker error releases the ops the swap under way opened (F5).

#![allow(
    clippy::doc_markdown,
    clippy::duration_suboptimal_units,
    clippy::expect_used,
    clippy::missing_docs_in_private_items,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Duration;

use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::core::invariants::{check, Violation};
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{
    Effect, Event, LoadKind, ModelId, Need, Op, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, Reply, Swap,
    SwapPhase, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::*;

/// The 30-minute wedge the review shows: a turn or an op left to the deadline
/// sweep instead of its failure path answering now.
const WEDGE: Duration = Duration::from_secs(31 * 60);

/// P1 (review item 1, probe `probe_swap_old_err`): an old's failed end (Unload
/// `Err`) leaves the old resident and current and serving, its op leaves the
/// table, the target's claimed `Load` ops are released (replica back to Cold),
/// and the batch is failed once with F2's text.
///
/// Python S1 step 5, `serve/router.py` L1485-1505: the old that could not be
/// ended stays resident and current and serves; F1 (`serve/router.py`
/// L1391-1397) fails the head's batch once and the queue moves on - the next
/// request for the new model tries again.
#[test]
fn an_old_whose_ending_fails_stays_resident_and_serves() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident_with_pid(&mut d, "a", 4245);
    let b = cold_model(&mut d, "b");
    let rb = primary(&d, b);

    let mark = d.mark();
    let tb = d.join(b);
    let opening = d.effects_since(mark).to_vec();
    let op = started_op_of(&opening, OpKind::Unload).expect("the swap opens the old's ending");

    let failed = d.complete_op(op, Err(Outcome::EngineStuck { message: "x".into() }));
    let failures = failed_turns(&failed);
    assert_eq!(failures.len(), 1, "F1 fails the batch once: {failed:?}");
    assert_eq!(failures[0].0, tb, "the batch that made the model load is failed");
    assert!(
        matches!(
            &failures[0].1,
            Outcome::EngineStuck { message } if message == "b did not load: x"
        ),
        "F2 keeps EngineStuck and names the model: {:?}",
        failures[0].1
    );
    assert_eq!(
        d.core().replicas[&ra].state,
        ReplicaState::Resident {
            placement: None,
            generation: resident_generation(d.core(), ra),
            pid: Some(4245),
            draining: None,
            drain_deadline: None,
        },
        "the old that could not be ended stays the resident it is (S1 step 5)"
    );
    assert_eq!(
        d.core().replicas[&rb].state,
        ReplicaState::Cold,
        "the target's claimed load is released back to Cold"
    );
    assert!(
        d.core().ops.is_empty(),
        "every op the swap opened is released: {:?}",
        d.core().ops
    );
    assert!(d.core().swap.is_none(), "F1: the swap goes");
    assert_eq!(
        d.core().errors.get(&b).map(String::as_str),
        Some("x"),
        "F3: the raw failure stands on the model"
    );

    // The old stays resident and current and serves: the next request for it is
    // granted at once (T3).
    let mark = d.mark();
    let ta = d.join(a);
    assert_eq!(
        granted(d.effects_since(mark)),
        vec![ta],
        "the old keeps serving while the new model's batch is failed"
    );

    // The queue moves on: the next request for the new model tries again (F1).
    end_turn(&mut d, ta);
    let mark = d.mark();
    let tb2 = d.join(b);
    let retry = d.effects_since(mark).to_vec();
    assert!(
        started_op_of(&retry, OpKind::Unload).is_some(),
        "the next request for the new model opens the swap again: {retry:?}"
    );
    assert!(
        matches!(d.core().turns[&tb2].state, TurnState::Queued { .. }),
        "and its turn waits for the swap"
    );
    d.assert_invariants();
}

/// P2a (review item 2, probe `probe_unload_busy_answer`): an unload the engine
/// answers Busy keeps serving - the op leaves the table, the engine goes back to
/// the state it serves from, the claim goes, and the next request is granted.
///
/// Python F10 answers busy (409) and the engine keeps serving (`Service.unload`
/// `serve/service.py` L956-989: "busy" changes nothing). The command's own answer
/// went out at acceptance (the actor closes a turn-less command's channel when
/// the event ends), so the fold answers the books with the result and leaves no
/// second orphan `Reply::Error` behind.
#[test]
fn an_unload_the_engine_answers_busy_keeps_serving() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident_with_pid(&mut d, "a", 4243);

    let mark = d.mark();
    d.step(Event::Unload(unload_of(a)));
    let op = started_op_of(d.effects_since(mark), OpKind::Unload).expect("the unload ends the engine");

    let answered = d.complete_op(op, Ok(OpResult::Busy));
    assert!(
        !answered
            .iter()
            .any(|effect| matches!(effect, Effect::Reply(Reply::Error { .. }))),
        "no second orphan reply for a command already answered: {answered:?}"
    );
    assert_eq!(
        d.core().replicas[&ra].state,
        ReplicaState::Resident {
            placement: None,
            generation: resident_generation(d.core(), ra),
            pid: Some(4243),
            draining: None,
            drain_deadline: None,
        },
        "the engine that answered busy keeps serving (F10)"
    );
    assert!(d.core().ops.is_empty(), "the op leaves the table: {:?}", d.core().ops);
    assert!(d.core().unloading.is_none(), "F10's finally: the claim goes");

    // The next request is granted at once: no 30-minute wedge to the deadline
    // sweep (T3: current, no swap, no unload, queue empty).
    let mark = d.mark();
    let ta = d.join(a);
    assert_eq!(
        granted(d.effects_since(mark)),
        vec![ta],
        "the model keeps serving after a busy unload"
    );
    d.assert_invariants();
}

/// P2b (review item 2, probe `probe_swap_old_unsupported`): a swap whose old
/// answers Unsupported fails the swap as F1 - the old stays resident, the target's
/// claimed load is released, the batch is failed once, and the next request tries
/// again.
///
/// Python S1 step 5: an old that did not end stays resident (`serve/router.py`
/// L1485-1505); F1 fails the batch once (`serve/router.py` L1391-1397). The
/// answer carries no error of its own, so the failure is the stuck note S1 step 1
/// and R2.4 step 2 give a model that could not be ended.
#[test]
fn a_swap_old_that_answers_unsupported_fails_the_swap_once() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident_with_pid(&mut d, "a", 4244);
    let b = cold_model(&mut d, "b");
    let rb = primary(&d, b);

    let mark = d.mark();
    let tb = d.join(b);
    let op = started_op_of(d.effects_since(mark), OpKind::Unload).expect("the swap opens the old's ending");

    let failed = d.complete_op(op, Ok(OpResult::Unsupported));
    let failures = failed_turns(&failed);
    assert_eq!(failures.len(), 1, "F1 fails the batch once: {failed:?}");
    assert_eq!(failures[0].0, tb, "the batch that made the model load is failed");
    assert!(
        matches!(
            &failures[0].1,
            Outcome::EngineStuck { message }
                if message == "b did not load: a could not be ended: the engine answered unsupported"
        ),
        "F2 keeps the stuck note: {:?}",
        failures[0].1
    );
    assert_eq!(
        d.core().replicas[&ra].state,
        ReplicaState::Resident {
            placement: None,
            generation: resident_generation(d.core(), ra),
            pid: Some(4244),
            draining: None,
            drain_deadline: None,
        },
        "the old that answered unsupported stays the resident it is"
    );
    assert_eq!(
        d.core().replicas[&rb].state,
        ReplicaState::Cold,
        "the claimed load is released"
    );
    assert!(
        d.core().ops.is_empty(),
        "every op the swap opened is released: {:?}",
        d.core().ops
    );
    assert!(d.core().swap.is_none(), "F1: the swap goes");

    // The old keeps serving, and the next request for the new model retries.
    let mark = d.mark();
    let ta = d.join(a);
    assert_eq!(granted(d.effects_since(mark)), vec![ta], "the old keeps serving");
    end_turn(&mut d, ta);
    let mark = d.mark();
    let _tb2 = d.join(b);
    assert!(
        started_op_of(d.effects_since(mark), OpKind::Unload).is_some(),
        "the next request tries again"
    );
    d.assert_invariants();
}

/// P3 (review item 3, probe `probe_dead_resident_then_request`): a resident whose
/// engine exits while idle goes Cold but stays resident and current; the grant
/// needs a Resident replica, so the pass would wait for a reply that never comes
/// and the request would hang to the queue deadline. The Python grants and
/// `ensure_loaded` restarts the engine on the placement it restarts on.
///
/// Python: `Service.load` `serve/service.py` L718-728 (the grant goes through and
/// the engine restarts); rule F7 ("a resident whose engine died is counted on the
/// placement `Service.load` restarts on"). The core's shape: the resident head
/// with no Resident replica and nothing in flight opens a load - a swap with no
/// olds - and the batch is served when it ends (T13 step 9).
#[test]
fn a_resident_whose_engine_died_restarts_for_its_request() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident_with_pid(&mut d, "a", 4242);
    let generation = resident_generation(d.core(), ra);

    let exited = d.step(Event::ProcessExited { pid: 4242, generation });
    assert!(exited.is_empty(), "the exit report books itself: {exited:?}");
    assert_eq!(d.core().replicas[&ra].state, ReplicaState::Cold, "the engine is gone");
    assert_eq!(d.core().residents, vec![a], "the model stays resident (F7)");
    assert_eq!(d.core().current, Some(a), "and current (F7)");

    let mark = d.mark();
    let t = d.join(a);
    let opening = d.effects_since(mark).to_vec();
    let op = started_op_of(&opening, OpKind::Load).expect("the resident head's dead engine restarts");
    assert!(
        matches!(d.core().turns[&t].state, TurnState::Queued { .. }),
        "the turn waits for the restart"
    );

    let finished = d.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(
        granted(&finished),
        vec![t],
        "the batch that made the model load is served (T13 step 9)"
    );
    assert!(
        matches!(d.core().replicas[&ra].state, ReplicaState::Resident { .. }),
        "the engine is up again"
    );
    assert!(d.core().swap.is_none());
    d.assert_invariants();
}

/// P4 (review item 4, probe `probe_hold_turn_expires`): a booked hold whose turn
/// waits past its queue deadline goes `Failed` through the one setter - the turn
/// leaves `Left`, the cards go to `card_errors` - instead of marking the turn
/// failed and leaving the hold `Booked` with its turn out of the queue (the
/// invariant `HoldTurnNotQueued`).
///
/// Python: R2.1's terminal move takes the books with it (`serve/router.py`
/// L1097-1123); R2.5 answers a reserve within the window - here the hold is
/// booked but its turn has not landed, so the answer is 202 pending, and the
/// expiry that follows takes the books with it.
#[test]
fn a_hold_whose_turn_expires_fails_the_hold() {
    let mut d = driver_co();
    let (a, _ra) = resident(d.core_mut(), "a", cards(&[0]));
    let ta = d.join(a);
    assert!(matches!(d.core().turns[&ta].state, TurnState::Running { .. }));

    reserve(&mut d, &[0], "h", None);
    let holds_before = d.core().holds.len();
    assert_eq!(holds_before, 1, "the reserve books");

    // The reserve is answered within the window (R2.5): 202 pending. The hold's
    // turn then waits past its queue deadline; the pass must not panic and the
    // hold must go terminal with its books.
    let mark = d.mark();
    let _ = d.advance(WEDGE);
    let effects = d.effects_since(mark).to_vec();
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Reply(Reply::Reserved {
                answer: flowtilla_router::core::types::ReserveAnswer::Pending,
                ..
            })
        )),
        "the waiting reserve is answered 202 within the window (R2.5): {effects:?}"
    );
    assert_eq!(d.core().holds.len(), 0, "the hold left the books (R2.1)");
    assert!(d.core().queue.is_empty(), "and its turn left the queue");
    let reason = d
        .core()
        .card_errors
        .get(&0)
        .cloned()
        .expect("the reason stands on the card it held (R2.1)");
    assert!(
        reason.contains("the request waited past its queue deadline"),
        "{reason}"
    );
    assert!(
        matches!(d.core().turns[&ta].state, TurnState::Running { .. }),
        "the resident's own turn is untouched"
    );
    d.assert_invariants();
}

/// P5 (review item 5, probe `probe_pick_outlives_expired_turn`): a placed model
/// picked while it waits behind a running resident, whose turn then expires past
/// its queue deadline: the pick must not outlive the turn that made it (F4's
/// tail, `serve/router.py` L1313-1314; R1.9) - the invariant `ChoiceWithoutWork`
/// refuses a pick without work.
#[test]
fn an_expired_turn_takes_its_pick_with_it() {
    let mut d = driver_co();
    let (a, _ra) = resident(d.core_mut(), "a", cards(&[0]));
    let ta = d.join(a);
    assert!(matches!(d.core().turns[&ta].state, TurnState::Running { .. }));
    let (b, _rb, _p) = placed(&mut d, "b", &[&[0]]);
    let tb = d.join(b);
    assert!(
        d.core().choice.contains_key(&b),
        "the pass places the head behind the running resident"
    );

    // The turn expires: no panic (the invariant checker runs inside every step),
    // and the pick goes with it.
    let _ = d.advance(WEDGE);
    assert!(
        matches!(d.core().turns[&tb].state, TurnState::Failed),
        "the expired turn is failed"
    );
    assert!(
        !d.core().choice.contains_key(&b),
        "F4's tail: the pick does not outlive the turn (R1.9)"
    );
    assert!(d.core().queue.is_empty());
    d.assert_invariants();
}

/// P6 (review item 6, probe `probe_coresident_off_placement`): with co-resident
/// off the worker never calls `_place` (`serve/router.py` L1365-1373), and a
/// placed model loads through `Service.load`, which uses `placements[0]` when
/// nothing is active (`serve/service.py` L725-726; rule T13). The swap must not
/// pick a placement for the head.
#[test]
fn a_placed_model_swaps_in_on_its_first_placement_when_coresident_is_off() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident(d.core_mut(), "a", cards(&[0]));
    let (b, _rb, p) = placed(&mut d, "b", &[&[0], &[1]]);

    let mark = d.mark();
    let _tb = d.join(b);
    let opening = d.effects_since(mark).to_vec();
    assert!(
        started_op_of(&opening, OpKind::Unload).is_some(),
        "the swap ends the current model first: {opening:?}"
    );
    assert!(
        !opening
            .iter()
            .any(|effect| matches!(effect, Effect::Log { line } if line.contains("placement"))),
        "the worker never places with co-resident off (T13): {opening:?}"
    );
    assert!(
        d.core().choice.is_empty(),
        "no pick is made for the head: {:?}",
        d.core().choice
    );
    assert_eq!(
        d.core().models[&b].active,
        Some(p[0]),
        "Service.load stands on placements[0] when nothing is active (service.py L725-726)"
    );
    assert_eq!(ra, primary(&d, a));

    // The swap completes on the first placement: the model is resident and current.
    let unload = started_op_of(d.effects(), OpKind::Unload).expect("the old's ending");
    let finished = d.complete_op(unload, Ok(OpResult::Done));
    let load = started_op_of(&finished, OpKind::Load).expect("the target's load starts");
    d.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(d.core().current, Some(b), "the model is current");
    assert!(d.core().residents.contains(&b));
    assert_eq!(
        d.core().models[&b].active,
        Some(p[0]),
        "the load ended on the placement it started on"
    );
    d.assert_invariants();
}

/// P7a (review item 7, probe `probe_pool_vram_give_up`): a pool's load held by
/// `min_free_vram_mib` gives up: every replica the swap claimed is released (the
/// gated one AND the siblings it claimed at S1 step 3), the batch is failed once,
/// and the swap goes. The next request opens a clean swap with both replicas
/// claimed again - no op of the dead swap is left dangling to the deadline sweep.
///
/// Python: S1's exception path ends the whole swap's work (`serve/router.py`
/// L1497-1523); F1 fails the batch once.
#[test]
fn a_pool_whose_load_gives_up_for_vram_releases_every_replica() {
    let mut d = Driver::new(Config {
        min_free_vram_mib: 10_000,
        ..Config::default()
    });
    let p = d.core().next_model();
    let r1 = cold_replica(d.core_mut(), p, cards(&[0]));
    let r2 = cold_replica(d.core_mut(), p, cards(&[1]));
    registered_model(d.core_mut(), "p", p, vec![r1, r2], Vec::new());
    d.core_mut().models.get_mut(&p).expect("the pool").pool = true;
    let snapshot = Snapshot {
        taken_at: d.now(),
        cards: [0u32, 1]
            .iter()
            .map(|c| CardReading {
                nvml_index: *c,
                cuda_index: Some(*c),
                total_mib: Some(40960),
                free_mib: Some(1000),
                processes: Some(Vec::new()),
            })
            .collect(),
        available_ram_mib: Some(65536),
    };
    d.step(Event::Hw(snapshot));

    let mark = d.mark();
    let t = d.join(p);
    assert!(
        d.effects_since(mark)
            .iter()
            .any(|effect| matches!(effect, Effect::Log { line } if line.contains("waits for"))),
        "the gated load waits for its VRAM: {:?}",
        d.effects_since(mark)
    );

    // The bound runs out: the load is refused, which is F1's transaction.
    let _ = d.advance(Duration::from_secs(16));
    let failures = failed_turns(d.effects());
    assert!(
        failures.iter().any(|(turn, error)| *turn == t
            && matches!(error, Outcome::GpuBusy { message } if message.contains("min_free_vram_mib"))),
        "the batch is failed with the refusal: {failures:?}"
    );
    assert_eq!(
        d.core().replicas[&r1].state,
        ReplicaState::Cold,
        "the gated replica is released"
    );
    assert_eq!(
        d.core().replicas[&r2].state,
        ReplicaState::Cold,
        "the sibling the swap claimed at S1 step 3 is released too"
    );
    assert!(
        d.core().ops.is_empty(),
        "no op of the dead swap dangles to the deadline sweep: {:?}",
        d.core().ops
    );
    assert!(d.core().swap.is_none(), "F1: the swap goes");

    // The next request opens a clean swap: both replicas are claimed again.
    let mark = d.mark();
    let t2 = d.join(p);
    let opening = d.effects_since(mark).to_vec();
    assert!(
        matches!(d.core().turns[&t2].state, TurnState::Queued { .. }),
        "the retry's turn waits for the swap"
    );
    assert!(
        d.effects_since(mark)
            .iter()
            .any(|effect| matches!(effect, Effect::Log { line } if line.contains("waits for"))),
        "the retry waits for its VRAM again: {opening:?}"
    );
    assert!(
        matches!(d.core().replicas[&r2].state, ReplicaState::Loading { .. }),
        "the retry claims the sibling again, under the new swap"
    );
    assert!(
        d.core().ops.values().all(|record| record.kind == OpKind::Load),
        "only the new swap's claimed loads are in the table: {:?}",
        d.core().ops
    );
    assert!(d.core().swap.is_some());
    d.assert_invariants();
}

/// P7b (review item 7, `vram.rs:33-45`): `free_of` read the model's FIRST
/// replica's cards for every replica, so a pool replica on card 1 was gated on
/// card 0. Each replica is judged on its OWN cards.
///
/// Python: `Service.free_vram_mib` reads the model's own GPUs
/// (`serve/service.py` L402-412), and a pool's replicas are the engines of their
/// own cards (P1: a swap loads and ends every replica).
#[test]
fn a_pool_replica_is_judged_on_its_own_cards_for_vram() {
    let mut d = Driver::new(Config {
        min_free_vram_mib: 10_000,
        ..Config::default()
    });
    let p = d.core().next_model();
    let r1 = cold_replica(d.core_mut(), p, cards(&[0]));
    let r2 = cold_replica(d.core_mut(), p, cards(&[1]));
    registered_model(d.core_mut(), "p", p, vec![r1, r2], Vec::new());
    d.core_mut().models.get_mut(&p).expect("the pool").pool = true;
    let reading = |card: u32, free: u64| CardReading {
        nvml_index: card,
        cuda_index: Some(card),
        total_mib: Some(40960),
        free_mib: Some(free),
        processes: Some(Vec::new()),
    };
    d.step(Event::Hw(Snapshot {
        taken_at: d.now(),
        cards: vec![reading(0, 40_000), reading(1, 1_000)],
        available_ram_mib: Some(65536),
    }));

    // Card 0 has the room: the primary's load starts. Card 1 does not.
    let mark = d.mark();
    let _t = d.join(p);
    let first = started_op_of(d.effects_since(mark), OpKind::Load).expect("the primary's load starts");
    assert_eq!(
        d.core().ops[&first].target,
        r1,
        "the primary loads on the card with the room"
    );
    // The sibling on card 1 is judged on card 1's reading, not card 0's: the
    // answer that ends the primary's load opens the sibling's start on the next
    // step, and the sibling waits instead of starting on a card that cannot hold
    // it (S1 step 7 loads the replicas one at a time).
    let next = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        !started_ops(&next)
            .iter()
            .any(|(replica, kind)| *replica == r2 && *kind == OpKind::Load),
        "the replica on the short card does not start: {next:?}"
    );
    assert!(
        next.iter()
            .any(|effect| matches!(effect, Effect::Log { line } if line.contains("waits for"))),
        "it waits for its own card's VRAM: {next:?}"
    );
    assert!(
        matches!(d.core().replicas[&r2].state, ReplicaState::Loading { .. }),
        "and its claim stands while it waits"
    );
    d.assert_invariants();
}

/// Review item 8 (LOW): `on_worker_error` set `swap = None` without releasing the
/// ops the swap under way opened. The guard releases them: an old mid-ending goes
/// back to the resident it is, the target's claimed loads go back to where they
/// were, and F5's head handling answers the batch.
///
/// Python: F5 (`serve/router.py` L1417-1443): the swap goes, the head is dealt
/// with the way a failed load is.
#[test]
fn a_worker_error_releases_the_ops_of_the_swap_under_way() {
    let mut d = Driver::new(Config::default());
    let (_a, ra) = resident_with_pid(&mut d, "a", 4246);
    let b = cold_model(&mut d, "b");
    let rb = primary(&d, b);

    let mark = d.mark();
    let tb = d.join(b);
    let opening = d.effects_since(mark).to_vec();
    let unload = started_op_of(&opening, OpKind::Unload).expect("the swap opens the old's ending");
    assert_eq!(d.core().ops[&unload].target, ra);
    // S1 step 3 claims the target's replicas before the olds end: the load op is
    // in the table on the replica's state, its start follows the ending.
    assert!(
        matches!(d.core().replicas[&rb].state, ReplicaState::Loading { .. }),
        "the target's replica is claimed for the load, not {:?}",
        d.core().replicas[&rb].state
    );
    let load = flowtilla_router::core::transitions::replica_op(&d.core().replicas[&rb].state)
        .expect("the target's replica is claimed for the load");
    assert!(d.core().ops.contains_key(&load), "the claimed load is in the table");

    let error = Outcome::EngineDied {
        message: "the pass fell over".into(),
    };
    let now = d.now();
    let effects = flowtilla_router::schedule::on_worker_error(d.core_mut(), Some(b), &error, now);

    assert!(d.core().swap.is_none(), "F5: the swap goes");
    assert!(
        !d.core().ops.contains_key(&unload) && !d.core().ops.contains_key(&load),
        "the ops the swap opened are released: {:?}",
        d.core().ops
    );
    assert!(
        matches!(d.core().replicas[&ra].state, ReplicaState::Resident { .. }),
        "the old mid-ending goes back to the resident it is: {:?}",
        d.core().replicas[&ra].state
    );
    assert_eq!(
        d.core().replicas[&rb].state,
        ReplicaState::Cold,
        "the claimed load goes back to where it was"
    );
    let failures = failed_turns(&effects);
    assert!(
        failures.iter().any(|(turn, _)| *turn == tb),
        "F5 fails the head's batch: {failures:?}"
    );
    assert_eq!(
        d.core().errors.get(&b).map(String::as_str),
        Some("the pass fell over"),
        "F5's raw error stands on the head"
    );
    d.assert_invariants();
}

/// Review item 9 (LOW): T13 step 5e - the load beside the residents must have its
/// held-parked copies ended before its cards are read, exactly as the head's does
/// (`serve/router.py` L1382-1384: `_held_parked(beside)` -> `_end_held_parked`).
/// A parked copy standing on a card the router may not use is ended outside the
/// wake, and the model is placed again on a card it may use.
///
/// The card is held by an outside process (R1.1b, `serve/router.py` L39:
/// `OUTSIDE_MIB = 4096`, compared strictly): a hold would not do, because a
/// booked hold's turn sits in the queue ahead of the beside model and blocks the
/// walk, and a landed hold's drain has already ended the copies on its cards
/// (R2.4 step 1). An outside process holds the card without either.
#[test]
fn a_model_loading_beside_ends_its_parked_copy_on_a_held_card() {
    let mut d = driver_cache();
    let (a, _ra) = resident(d.core_mut(), "a", cards(&[0]));
    let ta = d.join(a);
    assert!(matches!(d.core().turns[&ta].state, TurnState::Running { .. }));

    // D is parked on card 1 and has a second placement free on card 2.
    let (dd, rd, placements) = parked_model(&mut d, "D", 1, 2_000, &[2]);
    // The head E shares card 0 with the running resident A, so it is blocked and
    // D is the model that loads beside.
    let (e, _re, _pe) = placed(&mut d, "E", &[&[0]]);

    // An outside process holds more than `outside_mib` of card 1 (R1.1b): the
    // card D's parked copy stands on is one the router may not use.
    let snapshot = Snapshot {
        taken_at: d.now(),
        cards: (0..=2)
            .map(|card| CardReading {
                nvml_index: card,
                cuda_index: Some(card),
                total_mib: Some(80_000),
                free_mib: Some(if card == 1 { 0 } else { 80_000 }),
                processes: Some(if card == 1 {
                    vec![flowtilla_hw::hardware::GpuProcess {
                        pid: 999,
                        used_mib: Some(5_000),
                    }]
                } else {
                    Vec::new()
                }),
            })
            .collect(),
        available_ram_mib: Some(64 * 1024),
    };
    d.step(Event::Hw(snapshot));

    let _te = d.join(e);
    // The pass join(D) dispatches reads D's cards: the parked copy on the held
    // card ends first, D is placed again on the card it may use, and no swap
    // opens over the copy being ended.
    let mark = d.mark();
    let _td = d.join(dd);
    let effects = d.effects_since(mark).to_vec();
    assert!(
        started_ops(&effects)
            .iter()
            .any(|(replica, kind)| *replica == rd && *kind == OpKind::Evict),
        "the beside model's parked copy on the held card is ended (T13 step 5b/5e): {effects:?}"
    );
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Log { line } if line.contains("D on cards [2]")
        )),
        "D is placed again on the card it may use, never woken onto the held one: {effects:?}"
    );
    assert!(
        d.core().swap.is_none(),
        "no swap opens over the copy being ended: {:?}",
        d.core().swap
    );

    // Once the copy is ended, the beside swap opens on the placement D stands on.
    let evict = started_op_of(&effects, OpKind::Evict).expect("the parked copy is ended");
    let retry = d.complete_op(evict, Ok(OpResult::Done));
    assert!(
        started_ops(&retry)
            .iter()
            .any(|(replica, kind)| *replica == rd && *kind == OpKind::Load),
        "the beside swap loads D on its free placement: {retry:?}"
    );
    assert_eq!(
        d.core().models[&dd].active,
        Some(placements[1]),
        "the free placement stands"
    );
    d.assert_invariants();
}

/// The sweep bound the review shows for every wedge: after the fixes none of the
/// paths above needs it - a turn is answered when its failure happens, not 30
/// minutes later. This pins the queue deadline's own answer for the turns the
/// fixes leave waiting (a model behind a running request), so the deadline is a
/// bound and not the failure path.
#[test]
fn the_queue_deadline_still_answers_a_turn_nothing_can_serve() {
    let mut d = Driver::new(Config::default());
    let (a, _ra) = resident(d.core_mut(), "a", cards(&[0]));
    let ta = d.join(a);
    assert!(matches!(d.core().turns[&ta].state, TurnState::Running { .. }));
    let (b, _rb, _p) = placed(&mut d, "b", &[&[0]]);
    let tb = d.join(b);

    let _ = d.advance(Duration::from_secs(60));
    assert!(
        matches!(d.core().turns[&tb].state, TurnState::Queued { .. }),
        "inside the bound the turn waits"
    );
    let _ = d.advance(WEDGE);
    assert!(
        matches!(d.core().turns[&tb].state, TurnState::Failed),
        "past the bound the turn is answered failed"
    );
    d.assert_invariants();
}

/// Round 2 item 1 (probe `probe_dead_resident_coresident_on`): the restart of a
/// resident whose engine died runs with `co-resident` on too, and not only with
/// it off. T13 step 6 waits for a resident head's turns to end, and the
/// admission of step 2 needs a `Resident` engine to grant on, so a head whose
/// engine died while idle would be passed over twice and hang to the queue
/// deadline. The Python grants and `ensure_loaded` restarts the engine
/// (`Service.load`, `serve/service.py` L718-728; rule F7: "a resident whose
/// engine died is counted on the placement `Service.load` restarts on"), and the
/// core's shape is the swap with no olds the co-resident-off path opens - the
/// same restart, through the one helper both paths read.
#[test]
fn a_resident_whose_engine_died_restarts_with_coresident_on() {
    let mut d = driver_co();
    let (a, ra) = resident_with_pid(&mut d, "a", 4242);
    let generation = resident_generation(d.core(), ra);

    d.step(Event::ProcessExited { pid: 4242, generation });
    assert_eq!(d.core().replicas[&ra].state, ReplicaState::Cold, "the engine is gone");
    assert_eq!(d.core().residents, vec![a], "the model stays resident (F7)");
    assert_eq!(d.core().current, Some(a), "and current (F7)");

    let mark = d.mark();
    let t = d.join(a);
    let opening = d.effects_since(mark).to_vec();
    let op = started_op_of(&opening, OpKind::Load).expect("the resident head's dead engine restarts");
    assert!(
        matches!(d.core().turns[&t].state, TurnState::Queued { .. }),
        "the turn waits for the restart"
    );

    let finished = d.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(
        granted(&finished),
        vec![t],
        "the batch that made the model load is served (T13 step 9)"
    );
    assert!(
        matches!(d.core().replicas[&ra].state, ReplicaState::Resident { .. }),
        "the engine is up again"
    );
    assert!(d.core().swap.is_none());
    d.assert_invariants();
}

/// Round 2 item 2 (probe `probe_old_unload_overrun`): an `Unload` that ran out
/// its op deadline is the deadline sweep's, not the failure paths'. The sweep
/// takes the op out of the table, puts the replica in the state that names the
/// process that survived the bound (`Stuck`) and asks for the kill (design.md
/// §4.1, `crate::core::dispatch`); an owner that un-ends it first - back to the
/// `Resident` it is - leaves a hung engine serving the next request, which is
/// what routing every non-`Done` answer to the failure owner did. Only an
/// engine's own Busy/Unsupported/`Err` answer, inside its bound, goes there.
#[test]
fn an_overrun_unload_is_the_deadline_sweeps_to_stuck_and_kill() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident_with_pid(&mut d, "a", 4245);
    let b = cold_model(&mut d, "b");
    let _tb = d.join(b);

    let mark = d.mark();
    let _ = d.advance(WEDGE);
    let effects = d.effects_since(mark).to_vec();
    assert_eq!(
        killed(&effects),
        vec![4245],
        "the sweep kills the engine that never answered its ending"
    );
    assert!(
        matches!(
            d.core().replicas[&ra].state,
            ReplicaState::Stuck { pid, .. } if pid == 4245
        ),
        "the engine that survived the bound is Stuck, not the resident it was: {:?}",
        d.core().replicas[&ra].state
    );
    assert!(
        d.core().ops.is_empty(),
        "every op the swap opened is gone: {:?}",
        d.core().ops
    );

    // The hung engine is not serving: the next request for it waits instead of
    // being granted on an engine that never answered its ending.
    let ta = d.join(a);
    assert!(
        matches!(d.core().turns[&ta].state, TurnState::Queued { .. }),
        "the request is not granted on the hung engine"
    );
    d.assert_invariants();
}

/// Round 2 item 2's other half: a *claimed* unload (F10's, P3's) that runs out
/// its bound is the sweep's the same way - the engine that never answered is
/// Stuck and killed, not put back to the resident it serves from.
#[test]
fn an_overrun_claimed_unload_is_the_deadline_sweeps_to_stuck_and_kill() {
    let mut d = Driver::new(Config::default());
    let (a, ra) = resident_with_pid(&mut d, "a", 4243);

    let mark = d.mark();
    d.step(Event::Unload(unload_of(a)));
    let op = started_op_of(d.effects_since(mark), OpKind::Unload).expect("the unload ends the engine");
    assert_eq!(d.core().unloading, Some(a), "F10's claim stands while the op runs");
    assert!(
        d.core().ops.contains_key(&op),
        "the ending is in the table: {:?}",
        d.core().ops
    );

    let effects = d.advance(WEDGE);
    assert!(
        killed(&effects).contains(&4243),
        "the sweep kills the engine that never answered: {effects:?}"
    );
    assert!(
        matches!(
            d.core().replicas[&ra].state,
            ReplicaState::Stuck { pid, .. } if pid == 4243
        ),
        "the claimed engine that survived the bound is Stuck: {:?}",
        d.core().replicas[&ra].state
    );
    assert!(d.core().ops.is_empty(), "the op is gone: {:?}", d.core().ops);
    assert_eq!(
        d.core().unloading,
        None,
        "F10's finally ran whatever the engine said: the claim is not left standing"
    );
    d.assert_invariants();
}

/// Round 2 item 3 (probe `probe_hold_expiry_during_drain`): a hold whose turn
/// expires while its drain's `Unload` is in flight. `hold_to(Failed)` takes the
/// books with it and leaves the in-flight ending alone, so when that ending
/// answers the drain is gone: `drain_failed_by` is `None`, nothing is unloading
/// and no swap is under way. A Busy or an `Err` then falls to the last arm of
/// the ending's owner, which must un-end the old - the engine that did not end
/// stays the resident it is (`serve/router.py` L1502-1505) and its op leaves the
/// table with it - instead of leaving `Unloading{op}` with an op nobody owns: no
/// swap, nothing unloading, and the model's next request queued behind an
/// ending the drain has already given up on.
#[test]
fn a_hold_expiring_mid_drain_leaves_no_unload_behind() {
    for answer in [
        Ok(OpResult::Busy),
        Err(Outcome::EngineStuck {
            message: "x".to_string(),
        }),
    ] {
        let mut d = driver_co();
        let (a, ra) = resident(d.core_mut(), "a", cards(&[0]));
        let standing = d.core().replicas[&ra].state.clone();

        let mark = d.mark();
        reserve(&mut d, &[0], "h", None);
        let op = started_op_of(d.effects_since(mark), OpKind::Unload).expect("the drain ends the old");
        // The op's own bound is later than the queue's, so only the queue
        // deadline fires while the ending is in flight.
        d.core_mut().ops.get_mut(&op).expect("the op").deadline += Duration::from_secs(3600);

        let _ = d.advance(Duration::from_secs(30 * 60 + 5));
        assert!(
            d.core().holds.is_empty(),
            "the hold went terminal on its turn's expiry (R2.1)"
        );
        assert!(
            matches!(d.core().replicas[&ra].state, ReplicaState::Unloading { .. }),
            "the drain's ending is still in flight: {:?}",
            d.core().replicas[&ra].state
        );

        let answered = d.complete_op(op, answer.clone());
        assert!(
            !answered
                .iter()
                .any(|effect| matches!(effect, Effect::Reply(Reply::Error { .. }))),
            "no orphan reply for a command nobody took: {answered:?}"
        );
        assert_eq!(
            d.core().replicas[&ra].state,
            standing,
            "the old that did not end is the resident it was (serve/router.py L1502-1505)"
        );
        assert!(
            d.core().ops.is_empty(),
            "its op leaves the table with it: {:?}",
            d.core().ops
        );
        assert_eq!(d.core().residents, vec![a], "the model is still resident");
        assert_eq!(d.core().current, Some(a));

        // The router serves on: the model's next request is granted, not queued
        // behind an ending nobody owns.
        let mark = d.mark();
        let ta = d.join(a);
        assert_eq!(
            granted(d.effects_since(mark)),
            vec![ta],
            "the model serves on after the drain gave up on it ({answer:?})"
        );
        d.assert_invariants();
    }
}

/// Round 2 item 3's other half: a drain's `Unload` that answers `Done` after
/// its hold is gone. The old's ending did end the engine, so it stays ended -
/// Cold, out of `residents`, `current` the last resident left - and nothing is
/// booked for the hold that is no longer there: no hold, no error of its own,
/// no reply at all. That is T13 step 9's `head.state in _HOLD_TERMINAL` arm
/// (`serve/router.py` L1400-1402): "released or reaped while it was draining:
/// the olds are out and the cards are free again; a cancelled hold loads
/// nowhere".
#[test]
fn a_drain_that_ended_after_its_hold_expired_books_nothing_for_it() {
    let mut d = driver_co();
    let (a, ra) = resident(d.core_mut(), "a", cards(&[0]));

    let mark = d.mark();
    reserve(&mut d, &[0], "h", None);
    let op = started_op_of(d.effects_since(mark), OpKind::Unload).expect("the drain ends the old");
    d.core_mut().ops.get_mut(&op).expect("the op").deadline += Duration::from_secs(3600);

    let _ = d.advance(Duration::from_secs(30 * 60 + 5));
    let reason = d
        .core()
        .card_errors
        .get(&0)
        .cloned()
        .expect("the hold's own reason stands on its card (R2.1)");
    assert!(
        reason.contains("the request waited past its queue deadline"),
        "{reason}"
    );

    let answered = d.complete_op(op, Ok(OpResult::Done));
    assert!(answered.is_empty(), "the ended old answers nothing: {answered:?}");
    assert_eq!(d.core().replicas[&ra].state, ReplicaState::Cold, "the old stayed ended");
    assert!(d.core().residents.is_empty(), "and it is out of residents");
    assert_eq!(d.core().current, None, "`current` is the last resident left");
    assert!(d.core().holds.is_empty(), "no hold is booked for it");
    assert!(d.core().ops.is_empty(), "and its op is gone: {:?}", d.core().ops);
    assert_eq!(
        d.core().card_errors.get(&0).map(String::as_str),
        Some(reason.as_str()),
        "the hold's own reason is the only one the cards carry"
    );
    assert!(
        d.core().errors.is_empty(),
        "and no load error is booked: {:?}",
        d.core().errors
    );

    // The cards are the router's again: the model's next request loads it.
    let mark = d.mark();
    let _ta = d.join(a);
    assert!(
        started_op_of(d.effects_since(mark), OpKind::Load).is_some(),
        "the cards are free again, so the model loads on its next request"
    );
    d.assert_invariants();
}

/// Round 3 item 1 (probe `p_drain_overrun`): the drain's `Unload` overruns its op
/// deadline while the hold is still draining. The deadline sweep reports the
/// overrun as an `Err` with the op still in the table, and the drain block of
/// `on_op_done`'s Err arm must leave that ending standing for the sweep - the
/// round 2 item 2 guard, the same one `unending_olds` reads. `unended` here would
/// take the op out from under the sweep and put the hung engine back to the
/// resident it is, so the sweep finds no op and no engine is killed: the hung
/// engine serves the next request. The sweep owns it: the op leaves the table,
/// the replica goes `Stuck` on the process that survived the bound, the kill goes
/// out, and the hold is answered failed once.
#[test]
fn a_drain_overrun_is_left_to_the_deadline_sweep_to_stuck_and_kill() {
    let mut d = driver_co();
    let (_a, ra) = resident(d.core_mut(), "a", cards(&[0]));
    if let Some(e) = d.core_mut().replicas.get_mut(&ra) {
        if let ReplicaState::Resident { pid, .. } = &mut e.state {
            *pid = Some(5555);
        }
    }
    let mark = d.mark();
    reserve(&mut d, &[0], "h", None);
    assert!(
        started_op_of(d.effects_since(mark), OpKind::Unload).is_some(),
        "the drain ends the old"
    );
    // Push every queued turn's deadline later so only the op deadline fires.
    for t in d.core_mut().turns.values_mut() {
        if let TurnState::Queued { deadline, .. } = &mut t.state {
            *deadline += Duration::from_secs(3600);
        }
    }

    let effects = d.advance(WEDGE);
    assert!(
        killed(&effects).contains(&5555),
        "the sweep kills the engine that never answered its ending: {effects:?}"
    );
    assert!(
        matches!(
            d.core().replicas[&ra].state,
            ReplicaState::Stuck { pid, .. } if pid == 5555
        ),
        "the engine that survived the bound is Stuck, not the resident it was: {:?}",
        d.core().replicas[&ra].state
    );
    assert!(d.core().ops.is_empty(), "the op is gone: {:?}", d.core().ops);
    assert!(
        d.core().holds.is_empty(),
        "the hold is answered failed once and leaves the books: {:?}",
        d.core().holds
    );
    let reason = d
        .core()
        .card_errors
        .get(&0)
        .cloned()
        .expect("the hold's reason stands on its card");
    assert!(
        reason.contains("could not be ended"),
        "the hold is answered failed with the stuck note: {reason}"
    );
    d.assert_invariants();
}

/// Round 3 item 2 (probe `zz_cleanup_busy_kills`): a pool's failed load ends the
/// replica that did load, and that ending answers `Busy` - the engine could not be
/// ended, so the replica stays a resident one and the model is kept counted once,
/// at the end of `residents`, and made `current`. The failure's one owner must not,
/// however, end the placement or kill the replica it just kept: the load's own
/// failure already ran the release before the cleanup opened, and running it again
/// would kill every pid of the model - the kept engine included. The batch is
/// failed once and the swap goes; the kept replica stays `Resident` and `current`,
/// its process is not killed, and the model's `active` is left as it was.
#[test]
fn a_pool_cleanup_answering_busy_does_not_kill_the_replica_it_keeps() {
    let mut d = Driver::new(Config::default());
    let p = d.core().next_model();
    let r1 = cold_replica(d.core_mut(), p, cards(&[0]));
    let r2 = cold_replica(d.core_mut(), p, cards(&[1]));
    registered_model(d.core_mut(), "pool", p, vec![r1, r2], Vec::new());
    d.core_mut().models.get_mut(&p).expect("the pool").pool = true;

    let mark = d.mark();
    let turn = d.join(p);
    // The pool's load runs one replica at a time (S1 step 7): the primary's first,
    // then the sibling's, which fails.
    let first = started_op_of(d.effects_since(mark), OpKind::Load).expect("the primary's load starts");
    let after_first = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
    let second = started_op_of(&after_first, OpKind::Load).expect("the sibling's load starts");
    let after_second = d.complete_op(second, Err(Outcome::EngineDied { message: "boom".into() }));
    // S1's exception path ends the replica that loaded, and its ending answers
    // "busy": the engine could not be ended.
    let cleanup = started_op_of(&after_second, OpKind::Unload).expect("the loaded replica is ended");
    // The kept engine carries a pid, so a kill would be observable.
    if let Some(e) = d.core_mut().replicas.get_mut(&r1) {
        if let ReplicaState::Unloading { pid, .. } = &mut e.state {
            *pid = Some(7777);
        }
    }
    let active = d.core().models[&p].active;

    let answered = d.complete_op(cleanup, Ok(OpResult::Busy));
    assert!(
        !killed(&answered).contains(&7777),
        "the cleanup that answered busy does not kill the replica it keeps: {answered:?}"
    );
    assert!(
        matches!(
            d.core().replicas[&r1].state,
            ReplicaState::Resident { pid, .. } if pid == Some(7777)
        ),
        "the kept replica stays Resident on its engine: {:?}",
        d.core().replicas[&r1].state
    );
    assert_eq!(
        d.core().models[&p].active,
        active,
        "the cleanup's transaction does not end the placement"
    );
    assert!(
        matches!(d.core().turns[&turn].state, TurnState::Failed),
        "the batch is failed once"
    );
    assert_eq!(
        d.core().residents.iter().filter(|m| **m == p).count(),
        1,
        "the model is kept counted once, at the end of `residents`"
    );
    assert_eq!(d.core().current, Some(p), "and it is current");
    d.assert_invariants();
}

/// Round 3's check LOW: an overran pool cleanup fails the batch with the swap's
/// own load error, and not with the sweep's. The graceful end of the replica that
/// loaded ran out its op deadline, so `crate::core::dispatch`'s sweep reports it
/// as a failed `OpDone` carrying the overrun's own text - while the swap under way
/// stands `Failing` on the error its load failed with. That kept error is the one
/// F1 fails the batch with: the Python's `_swap` prints the cleanup's own failure
/// as a warning (`serve/router.py` L1515-1518, "warning: ending {new.model}
/// replica failed ({cleanup})") and its `return e` (L1519) is the load's.
#[test]
fn an_overran_pool_cleanup_fails_the_batch_with_the_loads_own_error() {
    let mut d = Driver::new(Config::default());
    let (p, _primary, _sibling, turn, first) = pool_with_primary_up(&mut d, 7001);
    let after_first = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
    let second = started_op_of(&after_first, OpKind::Load).expect("the sibling's load starts");
    let failure = d.complete_op(second, Err(Outcome::EngineDied { message: "boom".into() }));
    // S1's exception path ends the replica that loaded, and that ending is the one
    // whose bound goes: the sweep reports it with the op still in the table.
    let cleanup = started_op_of(&failure, OpKind::Unload).expect("the loaded replica is ended");
    assert!(
        d.core().ops.contains_key(&cleanup),
        "the cleanup's op is in the table for the sweep to report: {:?}",
        d.core().ops
    );
    d.core_mut().ops.get_mut(&cleanup).expect("the cleanup").deadline = d.now() + Duration::from_secs(1);

    let mark = d.mark();
    let _ = d.advance(Duration::from_secs(2));
    let swept = d.effects_since(mark).to_vec();
    let failures = failed_turns(&swept);
    assert_eq!(failures.len(), 1, "F1 fails the batch once: {swept:?}");
    assert_eq!(failures[0].0, turn, "the batch that made the pool load is failed");
    assert!(
        matches!(
            &failures[0].1,
            Outcome::EngineDied { message } if message == "pool did not load: boom"
        ),
        "the batch is failed with the swap's own load error, not the sweep's overrun text: {:?}",
        failures[0].1
    );
    assert!(
        killed(&swept).contains(&7001),
        "the sweep still owns the engine that survived its bound: {:?}",
        killed(&swept)
    );
    assert_eq!(
        d.core().errors.get(&p).map(String::as_str),
        Some("boom"),
        "F3: the raw failure stands on the model, and not the sweep's: {:?}",
        d.core().errors.get(&p)
    );
    d.assert_invariants();
}

// ------------------------------------------------ a pool load that fails (P1, S1) ----
//
// The probe `zr_primary_pid_at_failure` (`logs/zz_pool_probe.rs`): a pool whose
// second replica's load fails. S1's exception path ends the replicas that did
// load with one graceful `Unload` each (`serve/router.py` L1515-1519,
// `replica.swap_out()`), and the release that runs ahead of it
// (`schedule::on_op_done`'s `release`) must not kill them first: a kill of a
// loaded replica leaves the cleanup's `Busy` answer - which keeps a replica it
// could not end `Resident` and `current` - standing on a process the router
// already ended, so the next request is sent to a dead engine.
//
// What the Python does kill, the fix keeps killing: a start that hung, which
// `ProcessEngine` kills so the turn is not held (`serve/engine/process.py`
// L409-411), and an engine that survived its ending (`ProcessEngine.close`,
// L2185-2213, whose `EngineStuck` is the replica's `Stuck`).

/// A pool of `engines.len()` replicas, each on its own card, none loaded (P1):
/// the fixture `PoolRouting.make_router` builds and `tests/pools.rs`'s `pool_on`
/// stands up, over the cards the pool test above uses.
fn pool_of(driver: &mut Driver, name: &str, engines: &[&str]) -> (ModelId, Vec<ReplicaId>) {
    let model = driver.core().next_model();
    let replicas: Vec<ReplicaId> = engines
        .iter()
        .enumerate()
        .map(|(index, _)| {
            let card = u32::try_from(index).expect("a small card");
            cold_replica(driver.core_mut(), model, cards(&[card]))
        })
        .collect();
    registered_model(driver.core_mut(), name, model, replicas.clone(), Vec::new());
    driver.core_mut().models.get_mut(&model).expect("the model").pool = true;
    (model, replicas)
}

/// Book `pid` as `replica`'s engine process (`Event::Spawned`, rule R1.2): the
/// report must name the generation the replica's `Loading` state carries, so the
/// helper reads it off the state instead of the test naming it.
fn spawn_engine(driver: &mut Driver, replica: ReplicaId, pid: u32) {
    let generation = match &driver.core().replicas[&replica].state {
        ReplicaState::Loading { generation, .. } => *generation,
        other @ (ReplicaState::Cold
        | ReplicaState::Resident { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. }) => panic!("the replica is {other:?}, not loading"),
    };
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![pid],
    });
}

/// One replica of a pool load that ends well (S1 step 7, `serve/router.py`
/// L1493-1496): its engine is spawned on `pid` and its claimed `Load` op is
/// answered `Loaded`. The effects the answer carried are where the pool's next
/// replica's load starts (`swap::finish_swap`).
fn loads_well(driver: &mut Driver, replica: ReplicaId, op: OpId, pid: u32) -> Vec<Effect> {
    spawn_engine(driver, replica, pid);
    driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }))
}

/// The `Unload` ops an effect list started, in order (P1: S1's exception path
/// ends a pool's loaded replicas one op each).
fn unload_ops(effects: &[Effect]) -> Vec<OpId> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp {
                op,
                kind: OpKind::Unload,
                ..
            } => Some(*op),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::Log { .. } => None,
        })
        .collect()
}

/// The probe `zr_primary_pid_at_failure`: a two-replica pool whose second
/// replica's load fails. The release that runs first kills no loaded replica -
/// the primary is ended by the graceful `Unload` S1's exception path opens for
/// it - and that ending answering `Busy` keeps the primary `Resident` and
/// `current` on the process the router never ended, so the model's next request
/// has a live engine to go to.
#[test]
fn a_pool_load_failure_does_not_kill_the_replica_that_loaded() {
    let mut d = Driver::new(Config::default());
    let (p, replicas) = pool_of(&mut d, "pool", &["A", "A replica"]);
    let (primary, sibling) = (replicas[0], replicas[1]);

    let mark = d.mark();
    let turn = d.join(p);
    let first = started_op_of(d.effects_since(mark), OpKind::Load).expect("the primary's load starts");
    let after_first = loads_well(&mut d, primary, first, 7001);
    assert!(
        matches!(
            d.core().replicas[&primary].state,
            ReplicaState::Resident { pid: Some(7001), .. }
        ),
        "the primary loaded on its engine: {:?}",
        d.core().replicas[&primary].state
    );

    let second = started_op_of(&after_first, OpKind::Load).expect("the sibling's load starts");
    let failed = d.complete_op(second, Err(Outcome::EngineDied { message: "boom".into() }));
    assert!(
        killed(&failed).is_empty(),
        "a failed pool load kills no replica that loaded (serve/router.py L1515-1519 ends it with \
         `swap_out()`): {:?}",
        killed(&failed)
    );
    assert_eq!(
        started_ops(&failed),
        vec![(primary, OpKind::Unload)],
        "the replica that loaded is ended gracefully, one op of its own"
    );
    assert_eq!(
        d.core().replicas[&sibling].state,
        ReplicaState::Cold,
        "the replica whose load failed never came up, so its claim goes back to Cold"
    );

    // The ending answers `Busy`: the engine could not be ended, so it stays the
    // resident it is - on the process the router never ended.
    let cleanup = started_op_of(&failed, OpKind::Unload).expect("the loaded replica is ended");
    let answered = d.complete_op(cleanup, Ok(OpResult::Busy));
    assert!(
        !killed(&answered).contains(&7001),
        "the cleanup that answered busy keeps a live engine: {answered:?}"
    );
    assert_eq!(
        d.core().replicas[&primary].state,
        ReplicaState::Resident {
            placement: None,
            generation: resident_generation(d.core(), primary),
            pid: Some(7001),
            draining: None,
            drain_deadline: None,
        },
        "the kept replica stays Resident on the engine that was never killed"
    );
    assert_eq!(d.core().current, Some(p), "and the model may still run");
    assert!(
        matches!(d.core().turns[&turn].state, TurnState::Failed),
        "F1's transaction ran once the cleanup answered"
    );
    d.assert_invariants();
}

/// The probe's other half: the same failure with the ending answering `Done`.
/// The replica that loaded is down - `Cold`, and the model out of `residents` -
/// and no pid of it was killed on the way there.
#[test]
fn a_pool_load_failure_leaves_the_loaded_replica_cold_when_its_ending_answers_done() {
    let mut d = Driver::new(Config::default());
    let (p, replicas) = pool_of(&mut d, "pool", &["A", "A replica"]);
    let (primary, sibling) = (replicas[0], replicas[1]);

    let mark = d.mark();
    let turn = d.join(p);
    let first = started_op_of(d.effects_since(mark), OpKind::Load).expect("the primary's load starts");
    let after_first = loads_well(&mut d, primary, first, 7002);
    let second = started_op_of(&after_first, OpKind::Load).expect("the sibling's load starts");
    let failed = d.complete_op(second, Err(Outcome::EngineDied { message: "boom".into() }));
    assert!(
        killed(&failed).is_empty(),
        "a failed pool load kills no replica that loaded (serve/router.py L1515-1519): {:?}",
        killed(&failed)
    );
    assert_eq!(
        d.core().replicas[&sibling].state,
        ReplicaState::Cold,
        "the replica whose load failed never came up, so its claim goes back to Cold"
    );

    let cleanup = started_op_of(&failed, OpKind::Unload).expect("the loaded replica is ended");
    let answered = d.complete_op(cleanup, Ok(OpResult::Done));
    assert!(
        killed(&answered).is_empty(),
        "an ending that ended it kills nothing: {answered:?}"
    );
    assert_eq!(
        d.core().replicas[&primary].state,
        ReplicaState::Cold,
        "the replica whose ending answered well is down"
    );
    assert!(!d.core().residents.contains(&p), "and the model is not resident");
    assert_eq!(d.core().current, None, "`current` is the last resident left");
    assert!(d.core().swap.is_none(), "F1: the swap goes");
    assert!(
        matches!(d.core().turns[&turn].state, TurnState::Failed),
        "the batch is failed once"
    );
    d.assert_invariants();
}

/// A three-replica variant where one replica's load is still in flight when the
/// pool's load fails: the third replica's engine is up and its `Load` op is the
/// one being abandoned, so that engine alone is killed - the two that loaded are
/// ended by their own graceful `Unload`s and never killed. The Python kills a
/// start that hung so the turn is not held (`serve/engine/process.py` L409-411),
/// and the actor's report of one is an `EngineStuck`, which `swap::restart_load`
/// does not retry (it retries an `EngineDied` alone).
#[test]
fn a_pool_load_failure_kills_only_the_load_it_abandoned() {
    let mut d = Driver::new(Config::default());
    let (p, replicas) = pool_of(&mut d, "pool", &["A", "A replica", "A replica two"]);
    let (first_replica, second_replica, third) = (replicas[0], replicas[1], replicas[2]);

    let mark = d.mark();
    let turn = d.join(p);
    let one = started_op_of(d.effects_since(mark), OpKind::Load).expect("the first replica loads");
    let after_one = loads_well(&mut d, first_replica, one, 8001);
    let two = started_op_of(&after_one, OpKind::Load).expect("the second replica loads");
    let after_two = loads_well(&mut d, second_replica, two, 8002);
    let three = started_op_of(&after_two, OpKind::Load).expect("the third replica loads");
    spawn_engine(&mut d, third, 8003);
    let failed = d.complete_op(
        three,
        Err(Outcome::EngineStuck {
            message: "the start hung".into(),
        }),
    );

    assert_eq!(
        killed(&failed),
        vec![8003],
        "only the abandoned load's own engine is ended; the two that loaded are not \
         (serve/router.py L1515-1519, serve/engine/process.py L409-411): {:?}",
        killed(&failed)
    );
    assert_eq!(
        unload_ops(&failed).len(),
        2,
        "S1's exception path ends each replica that loaded, one op each"
    );
    for op in unload_ops(&failed) {
        let answered = d.complete_op(op, Ok(OpResult::Done));
        assert!(
            killed(&answered).is_empty(),
            "an ending that ended it kills nothing: {answered:?}"
        );
    }
    assert_eq!(
        d.core().replicas[&first_replica].state,
        ReplicaState::Cold,
        "the first replica is down"
    );
    assert_eq!(
        d.core().replicas[&second_replica].state,
        ReplicaState::Cold,
        "and so is the second"
    );
    assert!(
        matches!(
            d.core().replicas[&third].state,
            ReplicaState::Stuck { pid, .. } if pid == 8003
        ),
        "the abandoned load's engine survived its start, so it is Stuck on it: {:?}",
        d.core().replicas[&third].state
    );
    assert!(!d.core().residents.contains(&p), "the pool never became resident");
    assert!(
        matches!(d.core().turns[&turn].state, TurnState::Failed),
        "the batch is failed once"
    );
    d.assert_invariants();
}

// ------------------------------------------- round 2: the three paths (a)(b)(c) ----
//
// The probes `probe_ram_refuse`, `probe_vram_give_up` and `probe_worker_error`
// (`logs/zz_probe_poolkill.rs`): a pool whose primary loaded and whose sibling's
// load ends badly on one of the three paths that reach the failure owner
// without `on_op_done`'s Load-Err arm - the RAM refusal (`swap::refuse_load`),
// the VRAM give-up (`vram::give_up`) and the worker error (`fail::worker_error`).
// Round 1 stopped `end_placement` killing the replica that loaded, but those
// paths never opened S1's exception path's graceful ends (`serve/router.py`
// L1515-1519: every replica that loaded gets `swap_out()`), so the loaded
// replica was orphaned: `Resident{pid}` while the model was in no `residents`,
// `current` None, no swap and no op - the engine lived for ever and the pool's
// next request stayed Queued behind a swap that could not open on a `Resident`
// replica the books did not count. The fix makes the graceful end part of the
// one cleanup owner: every replica of the failed target that is `Resident` gets
// the same `Unload`, and the swap stays `Failing` until they answer, exactly as
// the S1 exception path does.

/// A machine reading for the pool fixtures: cards 0 and 1's free MiB and the
/// machine's free RAM.
fn machine(d: &Driver, card0_free: u64, card1_free: u64, ram_mib: u64) -> Snapshot {
    let reading = |card: u32, free: u64| CardReading {
        nvml_index: card,
        cuda_index: Some(card),
        total_mib: Some(40_960),
        free_mib: Some(free),
        processes: Some(Vec::new()),
    };
    Snapshot {
        taken_at: d.now(),
        cards: vec![reading(0, card0_free), reading(1, card1_free)],
        available_ram_mib: Some(ram_mib),
    }
}

/// The round-2 shape: a two-replica pool on cards 0 and 1, the turn that made
/// it load, the primary's `Load` op started and its engine up on `pid`. The
/// sibling's load has not started yet - what starts it is the failure's own
/// trigger, which differs per path.
fn pool_with_primary_up(d: &mut Driver, pid: u32) -> (ModelId, ReplicaId, ReplicaId, TurnId, OpId) {
    let (p, replicas) = pool_of(d, "pool", &["A", "A replica"]);
    let (primary, sibling) = (replicas[0], replicas[1]);
    let mark = d.mark();
    let turn = d.join(p);
    let first = started_op_of(d.effects_since(mark), OpKind::Load).expect("the primary's load starts");
    spawn_engine(d, primary, pid);
    assert!(
        matches!(d.core().replicas[&primary].state, ReplicaState::Loading { .. }),
        "the primary's load is in flight: {:?}",
        d.core().replicas[&primary].state
    );
    (p, primary, sibling, turn, first)
}

/// The failure ran: nothing of the replica that loaded was killed - S1's
/// exception path ends it with `swap_out()` (`serve/router.py` L1515-1519),
/// never a kill - and the graceful `Unload` is open for it, one op of its own.
fn the_failure_left_a_graceful_end(failure: &[Effect], primary: ReplicaId, pid: u32) {
    assert!(
        !killed(failure).contains(&pid),
        "the failure kills no replica that loaded: {:?}",
        killed(failure)
    );
    assert_eq!(
        started_ops(failure),
        vec![(primary, OpKind::Unload)],
        "the replica that loaded is ended gracefully, one op of its own"
    );
}

/// The graceful end's two answers, the way the S1 exception path's own cleanup
/// answers them (round 1's tests): `Done` ends the replica - `Cold`, the model
/// out of `residents` - and the pool's next request starts a load instead of
/// hanging Queued behind the swap the orphaned replica could never open; `Busy`
/// keeps it - `Resident` on the engine the router never ended, the model
/// `current` and counted once, its batch failed once (`serve/router.py`
/// L1518-1522).
fn the_graceful_end_answered(
    d: &mut Driver,
    failure: &[Effect],
    answer: OpResult,
    model: ModelId,
    primary: ReplicaId,
    pid: u32,
    turn: TurnId,
) {
    let cleanup = started_op_of(failure, OpKind::Unload).expect("the loaded replica is ended");
    let done = matches!(answer, OpResult::Done);
    let answered = d.complete_op(cleanup, Ok(answer));
    if done {
        assert!(
            killed(&answered).is_empty(),
            "an ending that ended it kills nothing: {answered:?}"
        );
        assert_eq!(
            d.core().replicas[&primary].state,
            ReplicaState::Cold,
            "the replica whose ending answered well is down"
        );
        assert!(!d.core().residents.contains(&model), "and the model is not resident");
        // The probes showed the orphan's next request stuck Queued: the swap
        // could not open on a `Resident` replica the books did not count.
        let mark = d.mark();
        let _retry = d.join(model);
        assert!(
            started_op_of(d.effects_since(mark), OpKind::Load).is_some(),
            "the next request for the pool starts a load instead of hanging Queued"
        );
    } else {
        assert!(
            !killed(&answered).contains(&pid),
            "the cleanup that answered busy keeps a live engine: {answered:?}"
        );
        assert!(
            matches!(
                d.core().replicas[&primary].state,
                ReplicaState::Resident { pid: at, .. } if at == Some(pid)
            ),
            "the kept replica stays Resident on the engine that was never killed: {:?}",
            d.core().replicas[&primary].state
        );
        assert_eq!(d.core().current, Some(model), "and the model may still run");
        assert_eq!(
            d.core().residents.iter().filter(|m| **m == model).count(),
            1,
            "the model is kept counted once, at the end of `residents`"
        );
        assert!(
            matches!(d.core().turns[&turn].state, TurnState::Failed),
            "F1's transaction ran once the cleanup answered"
        );
    }
    d.assert_invariants();
}

/// Round 2 item (a) (probe `probe_ram_refuse`): the RAM refusal at S1 step 7
/// (`swap::refuse_load`) reaches the failure owner through `fail_end`, and the
/// replica that loaded gets S1's exception path's graceful end like every other
/// path's - not a kill and not an orphan.
#[test]
fn a_ram_refusal_ends_the_replica_that_loaded_with_a_graceful_unload() {
    for answer in [OpResult::Done, OpResult::Busy] {
        let mut d = Driver::new(Config {
            ram_floor_mib: 0,
            ..Config::default()
        });
        let (p, primary, sibling, turn, first) = pool_with_primary_up(&mut d, 7001);
        // The sibling's need is measured and the machine's RAM falls while the
        // primary's load is in flight: the sibling's load is refused inside the
        // primary's answer (S1 step 7 loads one replica at a time).
        d.core_mut().replicas.get_mut(&sibling).expect("the sibling").ram_need = Need::Scalar(20_000);
        let short = machine(&d, 40_000, 40_000, 1_000);
        d.step(Event::Hw(short));
        let failure = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
        the_failure_left_a_graceful_end(&failure, primary, 7001);
        assert_eq!(
            d.core().replicas[&sibling].state,
            ReplicaState::Cold,
            "the refused load's claim goes back to Cold"
        );
        // The machine has room again for the retry the `Done` answer leaves.
        let roomy = machine(&d, 40_000, 40_000, 65_536);
        d.step(Event::Hw(roomy));
        the_graceful_end_answered(&mut d, &failure, answer, p, primary, 7001, turn);
    }
}

/// Round 2 item (b) (probe `probe_vram_give_up`): the VRAM give-up
/// (`vram::give_up`, the bounded wait's refusal) reaches the failure owner
/// through `fail_end`, and the replica that loaded gets the graceful end.
#[test]
fn a_vram_give_up_ends_the_replica_that_loaded_with_a_graceful_unload() {
    for answer in [OpResult::Done, OpResult::Busy] {
        let mut d = Driver::new(Config {
            min_free_vram_mib: 10_000,
            ..Config::default()
        });
        // Card 0 has the room, card 1 does not: the primary loads, the sibling's
        // load is held by the VRAM gate and gives up when the bound runs out.
        let tight = machine(&d, 40_000, 1_000, 65_536);
        d.step(Event::Hw(tight));
        let (p, primary, sibling, turn, first) = pool_with_primary_up(&mut d, 7001);
        let _held = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
        let failure = d.advance(Duration::from_secs(16));
        the_failure_left_a_graceful_end(&failure, primary, 7001);
        assert_eq!(
            d.core().replicas[&sibling].state,
            ReplicaState::Cold,
            "the given-up load's claim goes back to Cold"
        );
        the_graceful_end_answered(&mut d, &failure, answer, p, primary, 7001, turn);
    }
}

/// Round 2 item (c) (probe `probe_worker_error`): the worker error
/// (`fail::worker_error` -> `release`) reaches the failure owner, and the
/// replica that loaded gets the graceful end - the abandoned load's own engine
/// is still killed (it survived its start, `ProcessEngine.close` L2185-2213),
/// the loaded one is ended, not killed.
#[test]
fn a_worker_error_ends_the_replica_that_loaded_with_a_graceful_unload() {
    for answer in [OpResult::Done, OpResult::Busy] {
        let mut d = Driver::new(Config::default());
        let (p, primary, sibling, turn, first) = pool_with_primary_up(&mut d, 7001);
        let after_first = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
        let _second = started_op_of(&after_first, OpKind::Load).expect("the sibling's load starts");
        spawn_engine(&mut d, sibling, 7002);
        let error = Outcome::EngineDied {
            message: "the pass fell".into(),
        };
        let now = d.now();
        let failure = flowtilla_router::schedule::on_worker_error(d.core_mut(), Some(p), &error, now);
        the_failure_left_a_graceful_end(&failure, primary, 7001);
        assert!(
            matches!(
                d.core().replicas[&sibling].state,
                ReplicaState::Stuck { pid, .. } if pid == 7002
            ),
            "the abandoned load's engine survived its start, so it is Stuck on it: {:?}",
            d.core().replicas[&sibling].state
        );
        the_graceful_end_answered(&mut d, &failure, answer, p, primary, 7001, turn);
    }
}

/// Round 2 item 2 (LOW, invariant): a `Resident` replica belongs to a model in
/// `core.residents`, unless a swap or an op accounts for it. The round-1 orphan
/// is exactly the state it refuses: the primary's engine up on 7001 while the
/// pool is in no `residents`, no swap, no `current` and no op - the shape the
/// three paths above left behind before the fix (the probes
/// `logs/zz_probe_poolkill.rs` printed). With the item-1 fix planted out - the
/// graceful ends removed from the failure owner - the invariant fires on that
/// state inside every step that produces it
/// (`logs/tmp/mutate-poolkill.sh`'s invariant plant).
///
/// The states that account for a `Resident` replica outside `residents`, and why
/// (the checker's allowances): a swap under way for the model or an op any of its
/// replicas carries - a pool loads one replica at a time (S1 step 7), so a
/// replica that loaded mid-load is `Resident` while its model is not yet counted
/// (T13 step 9 counts it with the last answer), and a load or an ending in flight
/// moves the model's books with its answer. The check reads every model, one
/// engine or several: a single engine reaches `Resident` only through a load that
/// counts its model, so a lone `Resident` replica on an uncounted model is the
/// same orphan and is refused the same way (the last case below).
#[test]
fn an_orphan_resident_replica_is_a_violation() {
    let mut core = Core::new(Config::default());
    let model = core.next_model();
    let primary = cold_replica(&mut core, model, cards(&[0]));
    let sibling = cold_replica(&mut core, model, cards(&[1]));
    registered_model(&mut core, "pool", model, vec![primary, sibling], Vec::new());
    core.models.get_mut(&model).expect("the pool").pool = true;
    let generation = core.next_generation();
    core.replicas.get_mut(&primary).expect("the replica").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(7001),
        draining: None,
        drain_deadline: None,
    };
    // The round-1 orphan: the engine is up, the model is counted nowhere.
    assert_eq!(
        check(&core),
        Err(Violation::OrphanResident {
            replica: primary,
            model
        })
    );
    // The pool mid-load (S1 step 7): the primary loaded, the sibling's load is
    // in flight under the swap - the swap's record accounts for the primary
    // while the model is not yet counted, so the checker must not fire here.
    let op = core.next_op();
    core.replicas.get_mut(&sibling).expect("the sibling").state = ReplicaState::Loading {
        op,
        placement: None,
        generation: core.next_generation(),
        pid: None,
        kind: LoadKind::Weights,
    };
    core.ops.insert(
        op,
        Op {
            target: sibling,
            kind: OpKind::Load,
            deadline: std::time::Instant::now() + Duration::from_secs(60),
        },
    );
    core.swap = Some(Swap {
        op: Some(op),
        target: model,
        from: None,
        olds: Vec::new(),
        phase: SwapPhase::Loading,
        since: std::time::Instant::now(),
        waiting: 0,
        waking: Vec::new(),
    });
    assert_eq!(check(&core), Ok(()));
    // The same orphan on one engine: a lone replica `Resident` while its model
    // stands on no `residents`, no swap and no op. A single engine has no reading
    // of its own - a completed load counts its model (T13 step 9) - so the
    // checker refuses it exactly as it refuses the pool's loaded sibling.
    let mut core = Core::new(Config::default());
    let lone = core.next_model();
    let engine = cold_replica(&mut core, lone, cards(&[2]));
    registered_model(&mut core, "lone", lone, vec![engine], Vec::new());
    let generation = core.next_generation();
    core.replicas.get_mut(&engine).expect("the replica").state = ReplicaState::Resident {
        placement: None,
        generation,
        pid: Some(7002),
        draining: None,
        drain_deadline: None,
    };
    assert_eq!(
        check(&core),
        Err(Violation::OrphanResident {
            replica: engine,
            model: lone
        })
    );
}

/// Step-in (Claude), after the round-2 check's MEDIUM 1 (probe
/// `probe_worker_error_double_fail_and_late_turn`): F5's guard fails the head's
/// batch at once (`serve/router.py` L1416-1440 fails only the batch it handled).
/// The graceful end it opens must not fail the model's turns a second time when
/// it answers: a request that joined after the error is not refused - on `Busy`
/// the pool is resident and current and serves it; on `Done` it waits for the
/// next load.
#[test]
fn a_worker_error_fails_its_batch_once_and_spares_a_later_request() {
    for answer in [OpResult::Done, OpResult::Busy] {
        let mut d = Driver::new(Config::default());
        let (p, _primary, sibling, turn, first) = pool_with_primary_up(&mut d, 7001);
        let after_first = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
        let _second = started_op_of(&after_first, OpKind::Load).expect("the sibling's load starts");
        spawn_engine(&mut d, sibling, 7002);
        let error = Outcome::EngineDied {
            message: "the pass fell".into(),
        };
        let now = d.now();
        let failure = flowtilla_router::schedule::on_worker_error(d.core_mut(), Some(p), &error, now);
        let at_error = failed_turns(&failure).iter().filter(|(one, _)| *one == turn).count();
        assert_eq!(at_error, 1, "F5 fails the head's batch at once, once");
        let later = d.join(p);
        let cleanup = started_op_of(&failure, OpKind::Unload).expect("the graceful end of the primary");
        let answered = d.complete_op(cleanup, Ok(answer.clone()));
        assert!(
            failed_turns(&answered)
                .iter()
                .all(|(one, _)| *one != turn && *one != later),
            "{answer:?}: the answer fails neither the batch again nor the request that joined after the error: {:?}",
            failed_turns(&answered)
        );
        assert!(
            !matches!(
                d.core().turns.get(&later).map(|entry| &entry.state),
                Some(TurnState::Failed)
            ),
            "{answer:?}: the later request is not refused: {:?}",
            d.core().turns.get(&later).map(|entry| &entry.state)
        );
        // The failed swap is over; on `Done` the later request may already have
        // opened the next one (a fresh load), never a `Failing` one.
        assert!(
            !d.core()
                .swap
                .as_ref()
                .is_some_and(|swap| matches!(swap.phase, SwapPhase::Failing { .. })),
            "{answer:?}: the failed swap is over: {:?}",
            d.core().swap.as_ref().map(|swap| &swap.phase)
        );
        d.assert_invariants();
    }
}

/// Step-in (Claude), after the round-2 check's MEDIUM 2 (probe
/// `probe_worker_error_during_cleanup`): a worker error that lands while a
/// failed swap's graceful end is in flight leaves that cleanup alone. It neither
/// kills the replica being ended nor clears the swap the end's answer folds into
/// (which left the op to no fold and broke `OpDeadlineMissing`, then panicked on
/// the answer).
#[test]
fn a_worker_error_during_a_cleanup_leaves_the_cleanup_alone() {
    for answer in [OpResult::Done, OpResult::Busy] {
        let mut d = Driver::new(Config {
            ram_floor_mib: 0,
            ..Config::default()
        });
        let (p, primary, sibling, turn, first) = pool_with_primary_up(&mut d, 7001);
        d.core_mut().replicas.get_mut(&sibling).expect("the sibling").ram_need = Need::Scalar(20_000);
        let short = machine(&d, 40_000, 40_000, 1_000);
        d.step(Event::Hw(short));
        let failure = d.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
        let cleanup = started_op_of(&failure, OpKind::Unload).expect("the graceful end of the primary");
        let now = d.now();
        let error = Outcome::EngineDied { message: "x".into() };
        let during = flowtilla_router::schedule::on_worker_error(d.core_mut(), Some(p), &error, now);
        assert!(
            !killed(&during).contains(&7001),
            "the error does not kill the replica its cleanup is ending: {:?}",
            killed(&during)
        );
        assert!(d.core().swap.is_some(), "the cleanup's swap stands for its fold");
        assert_eq!(check(d.core()), Ok(()), "no op is left without its record");
        let answered = d.complete_op(cleanup, Ok(answer.clone()));
        let fails = failed_turns(&failure)
            .iter()
            .chain(failed_turns(&during).iter())
            .chain(failed_turns(&answered).iter())
            .filter(|(one, _)| *one == turn)
            .count();
        assert_eq!(fails, 1, "{answer:?}: the batch is failed once in all");
        assert!(d.core().swap.is_none(), "{answer:?}: the fold ends the swap");
        if answer == OpResult::Busy {
            assert!(
                matches!(d.core().replicas[&primary].state, ReplicaState::Resident { .. }),
                "Busy keeps the primary serving"
            );
        }
        d.assert_invariants();
    }
}

/// Step-in review's HIGH (probe `probe_a_pool_first_load_fails`): a pool whose
/// first load fails before any replica loaded has nothing to end gracefully, so
/// its failure is F1's at once - the batch failed once and the swap cleared - and
/// the router is not left with a `Failing` swap no op will ever fold.
#[test]
fn a_pool_whose_first_load_fails_fails_its_batch_and_clears_the_swap() {
    let mut d = Driver::new(Config::default());
    let (p, _primary, _sibling, turn, first) = pool_with_primary_up(&mut d, 7001);
    let failure = d.complete_op(first, Err(Outcome::EngineStuck { message: "boom".into() }));
    assert_eq!(
        failed_turns(&failure).iter().filter(|(one, _)| *one == turn).count(),
        1,
        "the batch is failed once at the load's failure"
    );
    assert!(d.core().swap.is_none(), "no swap is left standing: {:?}", d.core().swap);
    // A worker error afterwards finds no cleanup to leave alone; the later
    // request waits in the queue (the primary is Stuck and the worker backs
    // off), never behind a `Failing` swap no op will fold.
    let now = d.now();
    let _ = flowtilla_router::schedule::on_worker_error(
        d.core_mut(),
        Some(p),
        &Outcome::EngineDied { message: "w".into() },
        now,
    );
    let later = d.join(p);
    let _ = d.advance(Duration::from_secs(5));
    assert!(
        !d.core()
            .swap
            .as_ref()
            .is_some_and(|swap| matches!(swap.phase, SwapPhase::Failing { .. })),
        "no Failing swap stands with nothing in flight: {:?}",
        d.core().swap
    );
    assert!(
        matches!(
            d.core().turns.get(&later).map(|entry| &entry.state),
            Some(TurnState::Queued { .. })
        ),
        "the later request waits for its load, it is not refused"
    );
    d.assert_invariants();
}
