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
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{Effect, Event, OpKind, OpResult, Outcome, ReplicaState, Reply, TurnState};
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
