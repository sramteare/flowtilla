#![allow(clippy::expect_used, clippy::too_many_lines)]

mod common;

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_hw::hardware::{CardReading, PidIdentity, Snapshot};
use flowtilla_router::bounds::OP_DEADLINE;
use flowtilla_router::core::state::{Config, Replica};
use flowtilla_router::core::types::{
    Effect, Event, Generation, Join, Load, LoadKind, ModelId, Need, Op, OpId, OpKind, OpResult, Outcome, ReplicaId,
    ReplicaState, ReserveAnswer, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;

use common::{
    cards, cold_model, driver_cache, driver_co, end_turn, hold_on_card, parked_model, placed, reserve, reserved,
    reserved_by, resident, started_op_of, started_ops, WINDOW,
};

/// A pid liveness reading (R2.2 step 6): the actor's `PidProbe` answer.
fn liveness(driver: &mut Driver, pid: u32, start_time_ticks: u64, alive: bool) -> Vec<Effect> {
    driver.step(Event::PidLiveness {
        identity: PidIdentity { pid, start_time_ticks },
        alive,
    })
}

/// A holder's process was observed gone (R2.7).
fn holder_exited(driver: &mut Driver, pid: u32, start_time_ticks: u64) -> Vec<Effect> {
    driver.step(Event::HolderExited {
        identity: PidIdentity { pid, start_time_ticks },
    })
}

/// The fuzz found this: a reserve that parks on its pid's reading stamped that
/// pid onto an EXISTING hold of another holder it overlapped, before the
/// reading's own check refused the reserve for standing on that card (R2.2
/// step 9's `other`). The refusal then left the other holder's hold carrying
/// the refused reserve's pid, and the reap (R2.7) followed the wrong process:
/// the second holder's exit reaped the first holder's live hold.
///
/// Rule R2.2 (`docs/design-rules-cards-ram.md`): the checks run in order and a
/// refused reserve books nothing - it writes nothing on a hold it never made.
#[test]
fn a_refused_reserve_leaves_the_other_holders_pid_alone() {
    let mut driver = driver_co();
    // Holder a books card 0 with pid 101; the alive reading lets the booking
    // stand, and the pass it ends with drains the hold (nothing stands on it).
    let effects = reserve(&mut driver, &[0], "a", Some(101));
    assert!(
        reserved(&effects).is_empty(),
        "a booking that names a pid parks on the reading"
    );
    let a_hold = hold_on_card(&driver, 0);
    let effects = liveness(&mut driver, 101, 1, true);
    assert_eq!(
        reserved(&effects),
        vec![(a_hold, ReserveAnswer::Ok)],
        "card 0 lands resident and answers ok"
    );
    // Holder b extends over a's card: card 1 is fresh, card 0 stands for a,
    // so the booking parks on pid 202's reading and the reading must refuse it.
    let effects = reserve(&mut driver, &[0, 1], "b", Some(202));
    assert!(reserved(&effects).is_empty(), "b's booking parks on its reading");
    let b_hold = hold_on_card(&driver, 1);
    let effects = liveness(&mut driver, 202, 2, true);
    assert_eq!(
        reserved(&effects),
        vec![(b_hold, ReserveAnswer::Held("a".to_string()))],
        "the overlap is refused, naming a"
    );
    // The refusal of all-or-nothing: a's hold carries its own pid, untouched.
    let holds: Vec<(String, Option<PidIdentity>)> = driver
        .core()
        .holds
        .values()
        .map(|hold| (hold.holder.clone(), hold.pid))
        .collect();
    assert_eq!(
        holds,
        vec![(
            "a".to_string(),
            Some(PidIdentity {
                pid: 101,
                start_time_ticks: 1
            })
        )],
        "the refused reserve booked nothing and stamped nothing: a's hold keeps its own pid"
    );
    // And the reap follows the pid it reads: b's process exiting takes what
    // pid 202 stood for - which a refused reserve never booked, so nothing.
    holder_exited(&mut driver, 202, 2);
    assert_eq!(
        reserved_by(&driver, 0).as_deref(),
        Some("a"),
        "a's live hold was not reaped after b's pid exited"
    );
    assert_eq!(driver.core().holds.len(), 1, "only a's hold stands");
}

/// The same rule's second face of the same fuzz finding: the extend is over
/// the holder's OWN cards, and it is the holder's pid that dies. The booking
/// stamps the older hold (R2.2 step 10, before the reading - `FIX-10 E`'s
/// order), and the death reading then reaps what that stamp alone made the
/// pid stand for - so a reserve refused for its dead pid takes the holder's
/// older, pid-less card with it. R2.2: the refusal writes nothing, and the
/// reap follows only the processes a booking actually stood for.
#[test]
fn a_reserve_refused_for_its_dead_pid_reaps_nothing_it_only_stamped() {
    let mut driver = driver_co();
    // Job books card 1 with no pid: the hold lands resident and answers ok.
    let effects = reserve(&mut driver, &[1], "job", None);
    let first = hold_on_card(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(first, ReserveAnswer::Ok)],
        "nothing stands on card 1: the booking lands"
    );
    // The probe says pid 7 is gone: no hold carries it, so nothing moves.
    let effects = liveness(&mut driver, 7, 3, false);
    assert!(reserved(&effects).is_empty(), "no hold carries pid 7 yet");
    // Job extends to card 0 naming pid 7: the booking stamps its own older
    // hold, then the watcher's death reading refuses the reservation.
    let effects = reserve(&mut driver, &[0, 1], "job", Some(7));
    assert!(reserved(&effects).is_empty(), "the booking parks on its reading");
    let second = hold_on_card(&driver, 0);
    let effects = liveness(&mut driver, 7, 3, false);
    assert_eq!(
        reserved(&effects),
        vec![(
            second,
            ReserveAnswer::Invalid {
                message: "pid 7 is not running".to_string()
            }
        )],
        "the dead pid refuses the reservation"
    );
    // All or nothing: the stamp goes back with the refusal, so the death
    // reading reaps only the refused booking - the older card stands.
    let holds: Vec<(String, Vec<_>, Option<PidIdentity>)> = driver
        .core()
        .holds
        .values()
        .map(|hold| (hold.holder.clone(), hold.cards.iter().copied().collect(), hold.pid))
        .collect();
    assert_eq!(
        holds,
        vec![("job".to_string(), vec![1], None)],
        "the refused reserve took its stamp with it: job keeps card 1, pid-less as before"
    );
    assert_eq!(
        reserved_by(&driver, 1).as_deref(),
        Some("job"),
        "card 1 still shows job: the death reading followed no stamp it should not have"
    );
}

/// The fuzz found this (seed 2824, once a reserve may overlap a standing hold
/// again): a hold booked over a resident drained straight over a turn still
/// running on that resident's engine. The turn was a preload, so `running_by`
/// counted 0 (T1: a preload turn holds nothing) and the drain saw no reason to
/// wait - it opened the old's ending, the replica left `Resident`, and the
/// running turn was left on an unresident replica: the invariant
/// `RunningTurnNotResident`.
///
/// Rule R2.4: the drain ends an old only once the turns running on it are over.
/// Python: an ending never touches an engine a turn still holds - `swap_out` and
/// `evict` take the model's fifo and wait on it (`Service._take_turn`,
/// `serve/service.py` L710-716, taken at L738 and L784), `park` answers `busy`
/// while it is held (`Service.sleep` L846-847), and `Router._run` L1351 does not
/// start the drain behind a running turn at all. The drain waits, and ends the
/// old when the turn has left.
///
/// was a running preload until Q11(b); a granted Load turn is the hold-nothing
/// running turn now.
#[test]
fn a_hold_drain_waits_for_a_running_turn_that_holds_nothing() {
    let mut driver = driver_cache();
    let (old, replica) = resident(driver.core_mut(), "m0", cards(&[0]));
    // A `/v1/load` turn of the resident (F9): granted on its up engine over the
    // load the command found under way, it runs there and holds nothing, so the
    // running totals say nothing is running (T1).
    let turn = load_turn_granted_on_the_old(&mut driver, old);
    // A pid-less reserve on card 0 books and its drain runs in the same event.
    let effects = reserve(&mut driver, &[0], "job", None);
    let booked = hold_on_card(&driver, 0);
    assert!(reserved(&effects).is_empty(), "the answer waits for the hold (R2.5)");
    // The drain ends nothing under the running turn: it waits.
    assert!(
        started_ops(&effects).is_empty(),
        "the drain ended an engine while a turn still ran on it"
    );
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the old's engine stays resident under its running turn"
    );
    assert!(
        driver.core().holds.values().any(|hold| hold.holder == "job"),
        "the booked hold waits with its drain"
    );
    // The POST waits its second out and gets the Python's 202: the drain is held
    // back by the running turn (R2.3, R2.5).
    let effects = driver.advance(WINDOW);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "a turn running on the old holds the drain back"
    );
    assert!(
        started_ops(&effects).is_empty(),
        "the wait is still no ending over the running turn"
    );
    // The turn leaves and the drain opens the ending it owes, then lands.
    let mark = driver.mark();
    end_turn(&mut driver, turn);
    let started = driver.effects_since(mark);
    assert_eq!(
        started_ops(started),
        vec![(replica, OpKind::Park)],
        "with the turn gone the drain ends the old"
    );
    let park = started_op_of(started, OpKind::Park).expect("the drain's park");
    driver.complete_op(park, Ok(OpResult::Parked { held_mib: 3_000 }));
    assert_eq!(
        reserved_by(&driver, 0).as_deref(),
        Some("job"),
        "the wait was no wedge: with the old ended the hold lands on its card"
    );
}

/// The same finding's third face (followups "14fix: unstamp clears a hold that
/// held the same unverified pid before the booking"): the extend is over the
/// holder's OWN cards and the SAME pid, and the older hold still carries that
/// pid unverified when the extend books - the earlier reserve is parked on the
/// same reading. `book` stamps the older hold, which already carries the pid,
/// so the stamp changes nothing; the reading's `held` refusal then took the pid
/// back with `unstamp`, and the earlier reserve's hold lost the stamp the
/// earlier reserve gave it. R2.2 all-or-nothing: a refusal takes back the pids
/// the booking stamped - the ones its stamp changed from carrying none - and
/// leaves every other hold's pid alone; the reading that confirmed the older
/// hold stands.
#[test]
fn a_refused_extend_leaves_the_pid_an_earlier_reserve_stamped() {
    let mut driver = driver_co();
    // Holder b books card 1 without a pid: the hold lands resident and answers
    // ok, so the extend below stands on another holder's hold.
    let effects = reserve(&mut driver, &[1], "b", None);
    let b_hold = hold_on_card(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(b_hold, ReserveAnswer::Ok)],
        "card 1 lands resident and answers ok"
    );
    // Holder a books card 0 with pid 101: the hold parks on the reading and
    // carries pid 101 unverified until it arrives (R2.2 step 6).
    let effects = reserve(&mut driver, &[0], "a", Some(101));
    assert!(
        reserved(&effects).is_empty(),
        "a booking that names a pid parks on the reading"
    );
    let a_hold = hold_on_card(&driver, 0);
    // a extends over card 2 with the SAME pid 101: card 2 is fresh, so the
    // booking parks on the reading, and the booking stamps a's older hold -
    // which already carries the same unverified pid, so the stamp changes
    // nothing.
    let effects = reserve(&mut driver, &[0, 1, 2], "a", Some(101));
    assert!(reserved(&effects).is_empty(), "the extend parks on its reading");
    let extend_hold = hold_on_card(&driver, 2);
    // The reading arrives: it confirms a's older hold, lets the earlier reserve
    // stand, and refuses the extend for b's standing hold.
    let effects = liveness(&mut driver, 101, 7, true);
    assert_eq!(
        reserved(&effects),
        vec![
            (extend_hold, ReserveAnswer::Held("b".to_string())),
            (a_hold, ReserveAnswer::Ok),
        ],
        "the extend is refused for b's hold, and a's earlier reserve answers"
    );
    // All or nothing: the refused reserve took back only the pids its own stamp
    // changed - none here - so a's older hold still carries pid 101, the
    // reading's confirmation and all.
    assert_eq!(
        driver.core().holds.get(&a_hold).and_then(|hold| hold.pid),
        Some(PidIdentity {
            pid: 101,
            start_time_ticks: 7
        }),
        "a's older hold keeps the pid the earlier reserve stamped and the reading confirmed"
    );
}

#[test]
fn a_swap_does_not_open_on_a_head_whose_only_engine_cannot_load() {
    let mut driver = Driver::new(Config::default());
    let (_old, _) = resident(driver.core_mut(), "m0", common::cards(&[0]));
    let (head, replica, _) = placed(&mut driver, "m1", &[&[0]]);
    driver
        .core_mut()
        .replicas
        .get_mut(&replica)
        .expect("the head's replica")
        .state = ReplicaState::Stuck {
        pid: 9000,
        generation: Generation(1),
    };
    let turn = driver.core().next_turn();
    driver.step(Event::Join(Join {
        turn,
        model: head,
        holds: true,
        own_generation: false,
        session: None,
        prefix: String::new(),
    }));
    assert!(driver.core().swap.is_none(), "the head had no loadable engine");
}

/// The fuzz found this (seed 8839): the resident model had a granted preload turn
/// running on its engine, and the request that held the engine released it. The
/// pass saw `running == 0` (T13 step 7 - a granted preload turn holds nothing, T1,
/// so it counts in no running total) and started the swap: with the cache on it
/// opened the park on the old's engine, the replica left `Resident` under the
/// running preload, and the checker fired `RunningTurnNotResident`.
///
/// Rules S5 / T13 step 7 (`docs/design-rules-scheduling.md` §1-§2): "the swap
/// starts only when none of them has a running turn" - the counter is not the
/// rule, the running turn is, exactly as R2.4 step 2 learned for the hold drain
/// (`holds::drain::ending`, seed 2824: "a preload or a `/v1/load` turn holds
/// nothing (T1) so it is counted nowhere, yet it runs on its engine").
///
/// Python: `Router._run` (L1367) gates the swap on `self.running == 0`, but the
/// ending the swap then runs on an old never touches an engine a request still
/// holds: `swap_out` and `evict` take the model's fifo and wait on it
/// (`Service._take_turn`, `serve/service.py` L710-716, taken at L738 and L784) and
/// `park` answers busy while the fifo is held (`Service.sleep` L846-847). At Core
/// level the running turn is the fifo, so the swap waits, and the turn's own end
/// runs the pass that opens the park.
///
/// was a running preload until Q11(b); a granted Load turn is the hold-nothing
/// running turn now.
#[test]
fn a_swap_waits_for_a_running_load_turn_on_the_old() {
    let mut driver = Driver::new(Config {
        cache_mib: 40 * 1024,
        ..Config::default()
    });
    let (old, replica) = resident(driver.core_mut(), "m0", cards(&[0]));
    let head = cold_model(&mut driver, "m1");
    swap_waits_for_a_running_load_turn(&mut driver, old, head, replica, OpKind::Park);
}

/// The same rule on the `co-resident` gate (T13 step 5d, `running_by` of the
/// olds): a resident with a running turn that holds nothing on its engine must
/// not be swapped out by a conflicting head - and with no model to load beside,
/// the head waits.
/// Python: `Router._run` L1351 (`not any(self.running_by[r] for r in olds)`)
/// picks the head's swap up only over idle olds, and the ending it runs waits on
/// the old's fifo (`Service._take_turn`, `serve/service.py` L710-716) - the same
/// fifo the Core reads as a running turn (S5, R2.4 step 2).
///
/// was a running preload until Q11(b); a granted Load turn is the hold-nothing
/// running turn now.
#[test]
fn a_co_resident_swap_waits_for_a_running_load_turn_on_the_old() {
    let mut driver = driver_co();
    let (old, replica) = resident(driver.core_mut(), "m0", cards(&[0]));
    let (head, _, _) = placed(&mut driver, "m1", &[&[0]]);
    swap_waits_for_a_running_load_turn(&mut driver, old, head, replica, OpKind::Unload);
}

/// A `/v1/load` turn of `old` granted on its engine (F9), and the two readings
/// the wait tests share: the turn runs on the resident's engine, and no running
/// total counts it (T1: a Load turn holds nothing once granted) - the
/// hold-nothing running turn of the post-Q11(b) world, where a granted preload
/// turn ends at its grant and stands `Running` nowhere.
///
/// The shape is F9's `Grant::Load`: the command over a model whose engine is up
/// with a load still under way on a second engine - the pass grants the turn on
/// the up engine and it runs, holds nothing, answers nothing of its own. The
/// second engine's claim is the hand-built one `core_driver.rs` builds (the
/// `Loading` state carrying its op, the table carrying its record), and it is
/// withdrawn with the grant: the guard under test is the running turn's, and
/// the ending walk the tests then run must see the single engine they built.
fn load_turn_granted_on_the_old(driver: &mut Driver, old: ModelId) -> TurnId {
    let loading = driver.core_mut().next_replica();
    let op = driver.core_mut().next_op();
    let generation = driver.core_mut().next_generation();
    driver.core_mut().replicas.insert(
        loading,
        Replica {
            model: old,
            state: ReplicaState::Loading {
                op,
                placement: None,
                generation,
                pid: None,
                kind: LoadKind::Weights,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            // The load under way on the model's OTHER engine, off the cards the
            // tests hold or swap over (card 0 is the old's and the reserve's).
            cards: Some(BTreeSet::from([1])),
        },
    );
    driver
        .core_mut()
        .models
        .get_mut(&old)
        .expect("the old model")
        .replicas
        .push(loading);
    let deadline = driver.now() + OP_DEADLINE;
    driver.core_mut().ops.insert(
        op,
        Op {
            target: loading,
            kind: OpKind::Load,
            deadline,
        },
    );
    let turn = driver.core().next_turn();
    let effects = driver.step(Event::Load(Load { turn, model: old }));
    assert!(
        started_ops(&effects).is_empty(),
        "the up engine is no load to open, so the command starts nothing: {effects:?}"
    );
    assert!(
        matches!(
            driver.core().turns.get(&turn),
            Some(entry) if matches!(entry.state, TurnState::Running { .. })
        ),
        "the `/v1/load` turn is granted on the up engine over the load under way (F9)"
    );
    assert_eq!(
        driver.core().running_by.get(&old).copied().unwrap_or(0),
        0,
        "a Load turn holds nothing, so no running total counts it (T1)"
    );
    // The load under way leaves the books with the grant: what remains is the
    // resident the tests built, with a turn running on it that holds nothing.
    driver.core_mut().ops.remove(&op);
    driver.core_mut().replicas.remove(&loading);
    driver
        .core_mut()
        .models
        .get_mut(&old)
        .expect("the old model")
        .replicas
        .retain(|one| *one != loading);
    turn
}

/// The body the swap-waiting tests run: a `/v1/load` turn of the resident is
/// granted on its engine (F9) - it runs on it and holds nothing, so no running
/// total counts it (T1) - the head conflicting with the old waits with that
/// turn, and the turn's end runs the pass that opens the owed ending (`ending`).
fn swap_waits_for_a_running_load_turn(
    driver: &mut Driver,
    old: ModelId,
    head: ModelId,
    replica: ReplicaId,
    ending: OpKind,
) {
    let turn = load_turn_granted_on_the_old(driver, old);
    // The head that conflicts with the old must not swap it out from under the
    // turn running on its engine.
    let effects = driver.step(Event::Join(Join {
        turn: driver.core().next_turn(),
        model: head,
        holds: true,
        own_generation: false,
        session: None,
        prefix: String::new(),
    }));
    assert!(
        started_ops(&effects).is_empty(),
        "the swap ended the old's engine under a turn still running on it"
    );
    assert!(
        driver.core().swap.is_none(),
        "the swap waits with the turn: it does not open"
    );
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the old's engine stays resident under its running turn"
    );
    // The turn's end runs the pass again, and the swap opens the ending it owes.
    let mark = driver.mark();
    end_turn(driver, turn);
    let started = driver.effects_since(mark);
    assert_eq!(
        started_ops(started),
        vec![(replica, ending)],
        "with the turn gone the swap opens the ending it owes"
    );
}

/// The same rule with the model cache off, where the swap the co-resident-OFF
/// path opens ends its old with an `Unload` and not a park
/// ([`swap::open_parking`]'s `cache_mib == 0` arm, `schedule/swap.rs` L351-356):
/// the wait is S5's and not the cache's, so both arms of `open_ending` wait the
/// same. T13 step 7's `core.running == 0` is the counter; the old's running turn
/// is the rule.
///
/// was a running preload until Q11(b); a granted Load turn is the hold-nothing
/// running turn now.
#[test]
fn a_swap_waits_for_a_running_load_turn_with_the_cache_off() {
    let mut driver = Driver::new(Config::default());
    let (old, replica) = resident(driver.core_mut(), "m0", cards(&[0]));
    let head = cold_model(&mut driver, "m1");
    swap_waits_for_a_running_load_turn(&mut driver, old, head, replica, OpKind::Unload);
}

/// T13 step 5e's other face: the old has a turn running on it that holds
/// nothing, so the swap does not open over it - and the pass does the
/// constructive thing instead. A model that can stand beside the residents loads
/// while the head keeps its place in the queue, and the old's engine is ended
/// only once that turn has left it.
///
/// Python: `Router._run` L1351-1362 - `not any(self.running_by[r] for r in olds)`
/// fails, so the worker takes `beside = self._load_beside()` and swaps to that
/// instead; with none it waits (`self.cv.wait`).
///
/// was a running preload until Q11(b); a granted Load turn is the hold-nothing
/// running turn now.
#[test]
fn a_model_loads_beside_while_a_load_turn_runs_on_the_old() {
    let mut driver = driver_co();
    let (old, replica) = resident(driver.core_mut(), "m0", cards(&[0]));
    let (head, _, _) = placed(&mut driver, "m1", &[&[0]]);
    let (beside, beside_replica, _) = placed(&mut driver, "m2", &[&[1]]);
    let turn = load_turn_granted_on_the_old(&mut driver, old);
    // The head that conflicts with the old, and a model behind it that does not.
    driver.step(Event::Join(Join {
        turn: driver.core().next_turn(),
        model: head,
        holds: true,
        own_generation: false,
        session: None,
        prefix: String::new(),
    }));
    let effects = driver.step(Event::Join(Join {
        turn: driver.core().next_turn(),
        model: beside,
        holds: true,
        own_generation: false,
        session: None,
        prefix: String::new(),
    }));
    assert!(
        !started_ops(&effects).contains(&(replica, OpKind::Unload)),
        "the pass ended the old's engine under the turn still running on it"
    );
    assert!(
        started_ops(&effects).contains(&(beside_replica, OpKind::Load)),
        "the model that can load beside does, while the head waits"
    );
    assert!(
        matches!(
            driver.core().replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        ),
        "the old's engine stays resident under its running turn"
    );
    // The Load turn leaves, the beside's load answers, and the swap the head
    // was owed opens on the old then: the wait is no wedge.
    let load = started_op_of(&effects, OpKind::Load).expect("the beside's load");
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    let mark = driver.mark();
    end_turn(&mut driver, turn);
    assert!(
        driver.effects_since(mark).iter().any(|effect| matches!(
            effect,
            Effect::StartOp { replica: at, kind: OpKind::Unload, .. } if *at == replica
        )),
        "with the turn gone and the beside settled the swap ends the old"
    );
}

/// The fuzz found this (seed 373, shrunk with `FLOWTILLA_FUZZ_MAX_STEPS=15` and
/// `FLOWTILLA_FUZZ_DROP` to `join m0, join m1 (own generation), engine-exit,
/// reserve [0]`): a resident whose engine exited still stands on its card when a
/// hold books over it. `Event::ProcessExited` moves the replica to `Cold`, but the
/// model stays in `residents` (and `current`) - a dead resident - and the hold's
/// drain lands over it, tripping the invariant `ResidentOnHeldCard` (I4). The
/// reserve ends the dead resident at once, so the hold lands and answers ok.
///
/// The shrunk seed reaches the dead resident through a swap: m0 is resident on
/// card 0, m1 joins over it with its own generation, and the swap ends m0 and
/// loads m1 on card 0. m1's request turn is ended before its engine exits (as the
/// fuzz's settle does), so the exit finds nothing running on it.
///
/// Rule R2.4 / I4: a hold's cards are the holder's, and a resident with no engine
/// running on them is ended for the hold - an engine that is already dead ends at
/// once, with no kill and no unload. Python: `serve/router.py` L985-992 (the
/// reserve's `wanted`), and the drain that ends each old.
#[test]
fn a_reserve_ends_a_swapped_resident_whose_engine_exited() {
    let mut driver = driver_co();
    // m0 resident on card 0; m1 joins over it and the swap ends m0, loading m1.
    let (_m0, _m0_replica) = resident(driver.core_mut(), "m0", cards(&[0]));
    let (m1, m1_replica, _placements) = placed(&mut driver, "m1", &[&[0]]);
    let mark = driver.mark();
    let turn = driver.core().next_turn();
    driver.step(Event::Join(Join {
        turn,
        model: m1,
        holds: true,
        own_generation: true,
        session: None,
        prefix: String::new(),
    }));
    // The swap to m1 ends m0 (the old) first, then loads m1.
    let ending = started_op_of(driver.effects_since(mark), OpKind::Unload).expect("the swap opened an ending");
    driver.complete_op(ending, Ok(OpResult::Done));
    let load = started_op_of(driver.effects_since(mark), OpKind::Load).expect("the load follows the ending");
    // The actor's spawn report gives m1's engine its pid, so the exit can name it.
    let generation = match driver.core().replicas.get(&m1_replica).map(|entry| &entry.state) {
        Some(ReplicaState::Loading { generation, .. }) => *generation,
        other => panic!("the load did not open on m1: {other:?}"),
    };
    driver.step(Event::Spawned {
        replica: m1_replica,
        generation,
        pids: vec![7001],
    });
    driver.complete_op(load, Ok(OpResult::Loaded { measured_mib: None }));
    assert_eq!(driver.core().current, Some(m1), "the swap made m1 resident");
    // m1's request turn is ended before its engine exits, as the fuzz's settle
    // does: the exit then finds nothing running on it and moves it to Cold.
    assert!(
        matches!(
            driver.core().turns.get(&turn).map(|entry| &entry.state),
            Some(TurnState::Running { .. })
        ),
        "the swap's load served m1's turn"
    );
    end_turn(&mut driver, turn);
    let (pid, m1_generation) = match driver.core().replicas.get(&m1_replica).map(|entry| &entry.state) {
        Some(ReplicaState::Resident { pid, generation, .. }) => (pid.expect("the spawned engine"), *generation),
        other => panic!("the swap left m1 {other:?}"),
    };
    driver.step(Event::ProcessExited {
        pid,
        generation: m1_generation,
    });
    assert!(
        matches!(
            driver.core().replicas.get(&m1_replica).map(|entry| &entry.state),
            Some(ReplicaState::Cold)
        ),
        "the engine is gone"
    );
    assert!(
        driver.core().residents.contains(&m1),
        "before the reserve the dead resident still stands (the bug)"
    );
    // A reserve of card 0 ends the dead resident at once, so the hold lands.
    let effects = reserve(&mut driver, &[0], "h1", None);
    let hold = hold_on_card(&driver, 0);
    assert_eq!(
        reserved(&effects),
        vec![(hold, ReserveAnswer::Ok)],
        "the dead resident is ended for the hold, so it lands at once"
    );
    assert!(
        !driver.core().residents.contains(&m1),
        "the dead resident left `residents` for the hold"
    );
    driver.assert_invariants();
}

// --------------------------------------------- task A11: seed 10543's restart ----

/// What m0's engine needs on its next start (R4.1's measured need): the figure the
/// room check adds up.
const A11_NEED_MIB: u64 = 4_096;
/// What each parked copy holds, as its cache book (R3.2) and as the room the ending
/// of it frees (R4.6 step 4).
const A11_HELD_MIB: u64 = 4_000;
/// The RAM floor (R4.7), named here so the figures below read against it.
const A11_FLOOR_MIB: u64 = 4_000;
/// The model cache's budget: on, so a parked copy exists to make room with and the
/// floor guard looks (R4.8).
const A11_CACHE_MIB: u64 = 40_000;
/// Free RAM under the need: `TIGHT - NEED < FLOOR`, so the load has to make room,
/// and `TIGHT + HELD - NEED >= FLOOR`, so ending one parked copy is enough and the
/// check books an ending instead of refusing (R4.6 step 4's "refuse first").
const A11_TIGHT_MIB: u64 = 5_000;
/// Free RAM over the need: `ROOMY - NEED >= FLOOR`, so the room is there and the
/// held load decides to start.
const A11_ROOMY_MIB: u64 = 20_000;
/// The clock step between the ending's answer and the reading that follows it: the
/// room check decides on the first reading taken *after* the ending answered
/// (`ram::room`'s `room_ready`), and a reading of its own is one the clock has moved
/// past.
const A11_READ_STEP: Duration = Duration::from_millis(1);

/// A machine reading of `available_mib` free RAM and one card, stamped now.
fn a11_reading(driver: &Driver, available_mib: u64) -> Snapshot {
    Snapshot {
        taken_at: driver.now(),
        cards: vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(0),
            total_mib: Some(40_960),
            free_mib: Some(40_960),
            processes: Some(Vec::new()),
        }],
        available_ram_mib: Some(available_mib),
    }
}

/// The op of `kind` the core booked on `replica`, however its `StartOp` went: the
/// claim a load waits for room under is booked and not started.
fn a11_op_booked(driver: &Driver, replica: ReplicaId, kind: OpKind) -> OpId {
    *driver
        .core()
        .ops
        .iter()
        .find(|(_, record)| record.target == replica && record.kind == kind)
        .expect("the op is booked")
        .0
}

/// The state of `turn`, for an assertion's message.
fn a11_turn_state(driver: &Driver, turn: TurnId) -> TurnState {
    driver
        .core()
        .turns
        .get(&turn)
        .map_or(TurnState::Left, |entry| entry.state.clone())
}

/// The fuzz found this (seed 10543, the only failing seed of 20 000; shrunk with
/// `FLOWTILLA_FUZZ_MAX_STEPS=21` and
/// `FLOWTILLA_FUZZ_DROP=0,1,2,3,5,7,8,9,12,13,14,15,16,18,19`, which keeps
/// `join m1, load /v1/load m0, hw a reading, engine-exit, join m0, worker-error`):
/// a worker error against a restart that was waiting for RAM room wedged the model
/// for the length of an op's 30-minute bound.
///
/// The sequence the shrunk seed drives: m1 loads, `/v1/load m0` parks m1 and loads
/// m0, a reading of the machine, m0's engine exits while idle - so m0 stays
/// resident and `current` (F7) with its engine `Cold` - and m0's request restarts
/// it through the swap with no olds (`schedule::restart_dead_engine` ->
/// `swap::start_swap`, F7 / `Service.ensure_loaded`). That restart's weights load
/// waits for the RAM room it needs like any other (rule R4.6 at S1 step 7): the
/// room check books an ending of the parked m1, leaves a `RoomHold` naming the
/// load, and no engine start goes out until the room is made.
///
/// The worker error (F5) then clears the swap so it cannot answer busy for ever,
/// and the review's item 8 made the one owner (`schedule::fail`) release what the
/// swap opened first. The release was skipped wherever the target is resident and
/// `current` - "a head that is resident and `current` loaded before the error and is
/// left alone" - which for a swap under way is the restart: the model is resident
/// and `current` *because* its engine died, so there is no engine to leave alone.
/// What the swap had opened and not started stayed behind - the `Load` op whose
/// `StartOp` never went out, the `Loading` replica carrying it and the room hold -
/// and the pass that follows reads `restartable_head`, which refuses a model with an
/// op under way on any of its replicas. Nothing ever started or ended that claim
/// again: m0 was "loading" until the op's bound ran out and its turns never ran (the
/// fuzz's liveness findings: the queue did not drain, the join was never answered).
///
/// The fix is the guard's - "loaded" reads the engines, not the books - and this is
/// what it owed: the error ends the swap's unstarted load and its room hold, the
/// pass that follows restarts the model, the room is made a second time on the
/// parked copy the first ending left standing, and the request is served once the
/// reading with room lands.
///
/// Rule F5 (`docs/design-rules-scheduling.md` §4) and R4.6 step 4's re-read; the
/// one owner is `schedule::fail`'s `release`.
#[test]
fn a_worker_error_ends_the_restart_that_was_waiting_for_room() {
    let mut driver = Driver::new(Config {
        co_resident: false,
        cache_mib: A11_CACHE_MIB,
        ram_floor_mib: A11_FLOOR_MIB,
        ..Config::default()
    });
    let (m0, r0) = resident(driver.core_mut(), "m0", None);
    driver.core_mut().replicas.get_mut(&r0).expect("the engine").ram_need = Need::Scalar(A11_NEED_MIB);
    let (pid, generation) = match driver.core().replicas.get(&r0).map(|entry| &entry.state) {
        Some(ReplicaState::Resident { pid, generation, .. }) => {
            (pid.expect("the fixture's engine has a pid"), *generation)
        }
        other => panic!("the fixture's engine is {other:?}, not resident"),
    };
    // The machine is under the room the load needs (R4.6 step 4's figures).
    driver.step(Event::Hw(a11_reading(&driver, A11_TIGHT_MIB)));
    // m0's engine exits while idle: the model stays resident and `current` (F7).
    driver.step(Event::ProcessExited { pid, generation });
    assert_eq!(
        driver.core().replicas[&r0].state,
        ReplicaState::Cold,
        "the engine is gone"
    );
    assert_eq!(driver.core().residents, vec![m0], "the model stays resident (F7)");
    // The parked copies the room is made from, stood up after the exit: R3.4 prunes
    // a parked copy whose engine ended by itself, and these have none of their own.
    // Two, because the restart the error leaves standing makes room a second time
    // and the copy the first ending took is not one an ending runs on twice.
    parked_model(&mut driver, "m1", 0, A11_HELD_MIB, &[1]);
    parked_model(&mut driver, "m2", 1, A11_HELD_MIB, &[0]);

    // The request restarts m0, and the restart waits for RAM room: the `Load` op is
    // booked on the engine and its `StartOp` is held while the room is made.
    let mark = driver.mark();
    let turn = driver.join(m0);
    let first = driver.effects_since(mark);
    let load1 = a11_op_booked(&driver, r0, OpKind::Load);
    assert_eq!(
        started_op_of(first, OpKind::Load),
        None,
        "the restart's engine start is held for room"
    );
    let evict1 = started_op_of(first, OpKind::Evict).expect("the room is made by ending the parked copy");
    assert_eq!(
        driver.core().room.as_ref().map(|hold| hold.replica),
        Some(r0),
        "the hold names the load that waits for it"
    );
    assert_eq!(
        driver.core().room.as_ref().and_then(|hold| hold.evict),
        Some(evict1),
        "the hold carries the ending the check booked"
    );
    assert!(
        matches!(
            driver.core().replicas[&r0].state,
            ReplicaState::Loading {
                op,
                kind: LoadKind::Weights,
                pid: None,
                ..
            } if op == load1
        ),
        "the restart's claim stands while it waits: {:?}",
        driver.core().replicas[&r0].state
    );

    // The worker pass dies (F5) with the restart waiting.
    let failure = driver.step(Event::WorkerError {
        head: Some(m0),
        error: Outcome::EngineDied {
            message: "the pass fell over".to_string(),
        },
    });

    // The error ended the swap, and what the swap had opened and not started ended
    // with it: the `Load` op whose `StartOp` never went out is out of the table.
    // That op is what wedged the model - the pass reads `restartable_head`, which
    // refuses a model with an op under way on any of its replicas, so nothing ever
    // started or ended the claim again and the model's turns waited for ever.
    assert!(
        !driver.core().ops.contains_key(&load1),
        "the load whose start never went out ends with the swap: {:?} stands",
        driver.core().ops.get(&load1)
    );
    assert!(
        matches!(a11_turn_state(&driver, turn), TurnState::Queued { .. }),
        "F5's head handling leaves a resident `current` head's batch alone: {:?}",
        a11_turn_state(&driver, turn)
    );

    // The pass that follows restarts the model, and that restart waits for room a
    // second time - on the parked copy the first ending left standing - exactly as
    // the first one was held.
    let evict2 = started_op_of(&failure, OpKind::Evict).expect("the restart makes room again");
    assert_ne!(evict2, evict1, "the restart books its own ending");
    assert_eq!(
        started_op_of(&failure, OpKind::Load),
        None,
        "the restart's engine start is held for room again"
    );
    assert_eq!(
        driver.core().room.as_ref().and_then(|hold| hold.evict),
        Some(evict2),
        "the room hold that stands is the restart's own"
    );
    let load2 = a11_op_booked(&driver, r0, OpKind::Load);
    assert_ne!(load2, load1, "the restart claims the engine again");

    // The ending answers, and the check takes the figure it has and asks for the
    // reading to decide on (R4.6 step 4's re-read): still no engine start.
    let answered = driver.complete_op(evict2, Ok(OpResult::Done));
    assert_eq!(
        started_op_of(&answered, OpKind::Load),
        None,
        "the check waits for the reading taken after the ending"
    );
    assert!(
        matches!(
            driver.core().replicas[&r0].state,
            ReplicaState::Loading { op, .. } if op == load2
        ),
        "the claim stands until the room is made"
    );

    // A reading with room, taken after that ending: the held load decides on it and
    // its engine start goes out at last.
    driver.advance(A11_READ_STEP);
    let mark = driver.mark();
    driver.step(Event::Hw(a11_reading(&driver, A11_ROOMY_MIB)));
    let started = driver.effects_since(mark);
    assert_eq!(
        started_op_of(started, OpKind::Load),
        Some(load2),
        "the restart's engine starts once the room is there"
    );
    assert_eq!(driver.core().room, None, "the hold is spent once the load starts");

    // And the answer to the load finishes the restart: the batch that made it loads
    // is served (T13 step 9).
    driver.complete_op(load2, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(
        matches!(a11_turn_state(&driver, turn), TurnState::Running { .. }),
        "the request is served: {:?}",
        a11_turn_state(&driver, turn)
    );
    driver.assert_invariants();
}
