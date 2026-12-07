//! FIX-ROUND probes from the independent DeepSeek review of the card holds
//! (`logs/review.md`), the Core-level booking items: the all-or-nothing of a
//! refused pid reserve (MEDIUM 4) and the pid liveness the drain waits on
//! (HIGH 2 / MEDIUM 3).
//!
//! Ported without HTTP on the `tests/common/mod.rs` fixtures (see
//! `tests/holds_booking.rs` and `tests/holds_review.rs` for the same harness).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

mod common;

use std::collections::BTreeMap;

use flowtilla_hw::hardware::PidIdentity;
use flowtilla_router::actor::{Hooks, Router};
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{Card, Effect, Event, HoldId, HoldState, Reply, Reserve, ReserveAnswer, TurnId};
use flowtilla_router::driver::Driver;

use common::readings::{settle_reading, ScriptedMachine};
use common::{cards, drive, driver_co, end_turn, reserve, reserved, reserved_by, resident, settle};

/// A pid liveness reading (R2.2 step 6): the actor's `PidProbe` answer.
fn liveness(driver: &mut Driver, pid: u32, start_time_ticks: u64, alive: bool) -> Vec<Effect> {
    driver.step(Event::PidLiveness {
        identity: PidIdentity { pid, start_time_ticks },
        alive,
    })
}

/// A POST /v1/cards reserve with a fresh turn id.
fn reserve_with_turn(driver: &mut Driver, cards: &[Card], holder: &str, pid: Option<u32>) -> (TurnId, Vec<Effect>) {
    let turn = driver.core().next_turn();
    let effects = driver.step(Event::Reserve(Reserve {
        cards: cards.to_vec(),
        holder: holder.to_string(),
        pid,
        turn,
    }));
    (turn, effects)
}

/// Whether `effects` asks the actor to probe `pid` (R2.2 step 6: the pid the
/// reserve named is watched).
fn probes_pid(effects: &[Effect], pid: u32) -> bool {
    effects
        .iter()
        .any(|effect| matches!(effect, Effect::PidProbe { identity, .. } if identity.pid == pid))
}

/// The id of the (one) hold standing for `card`.
fn hold_on(driver: &Driver, card: Card) -> HoldId {
    *driver
        .core()
        .holds
        .iter()
        .find(|(_, hold)| hold.cards.contains(&card))
        .expect("the card is held")
        .0
}

/// MEDIUM 4: a reserve that parks on a pid must not apply step 10's side
/// effects until the reading accepts it. Here y extends onto a card another
/// holder owns, so the parked booking is refused on the reading - and the
/// `last_error` the last hold left on y's fresh card must stand. Python
/// computes `other` before the booking and only clears `card_errors` and ends
/// the picks (`_end_choice`) inside the booking branch (`router.py` 1001-1014);
/// the Rust defers both to `step_ten`, so a refusal (`pid_liveness`, the `other`
/// arm) leaves them untouched (all or nothing). `book`'s `apply_side_effects`
/// gates the `card_errors` clear and the pick end on one line, so the surviving
/// `last_error` here is the observable half of both.
#[test]
fn a_refused_pid_reserve_clears_no_card_error_and_ends_no_pick() {
    let mut driver = driver_co();
    // Card 1 stands reserved for holder "x".
    reserve(&mut driver, &[1], "x", None);
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("x"));
    // Card 0 carries a `last_error` from a failed hold.
    driver
        .core_mut()
        .card_errors
        .insert(0, "card 0: the last hold failed".to_string());

    // y reserves [0, 1] with a live pid: card 0 is fresh, card 1 is x's. The
    // reserve parks on the pid (nothing is answered yet) and, because the
    // booking is only provisional, it applies none of step 10's effects.
    let (_turn, effects) = reserve_with_turn(&mut driver, &[0, 1], "y", Some(555));
    assert!(reserved(&effects).is_empty(), "the reserve parks, answering nothing");
    assert!(probes_pid(&effects, 555), "the parked reserve watches the pid");
    let booked = hold_on(&driver, 0); // the provisional hold on card 0
    assert!(
        driver.core().card_errors.contains_key(&0),
        "the provisional booking must not clear card 0's last_error, got {:?}",
        driver.core().card_errors
    );

    // The reading arrives: the pid is alive, but card 1 is x's, so the whole
    // reserve is refused `held` naming x on the booked record.
    let effects = liveness(&mut driver, 555, 9, true);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Held("x".to_string()))],
        "the refusal names the booked record and the other holder"
    );

    // The refusal took the provisional booking back: the booked record is gone
    // and card 0 is free again.
    assert!(
        !driver.core().holds.contains_key(&booked),
        "the provisional hold on card 0 is taken back"
    );
    assert!(reserved_by(&driver, 0).is_none(), "card 0 ends unreserved");
    assert_eq!(reserved_by(&driver, 1).as_deref(), Some("x"), "x keeps card 1");
    // The `last_error` the failed hold left on the fresh card 0 still stands: a
    // refusal that never stood cleared nothing (and ended no pick, same line).
    assert!(
        driver.core().card_errors.contains_key(&0),
        "the refused reserve must not clear card 0's last_error, got {:?}",
        driver.core().card_errors
    );
    assert!(driver.core().pending.is_empty(), "the refusal leaves nothing parked");
}

/// HIGH 2: a repeat `reserve` with a live pid on a booked hold must WATCH the
/// pid so its stamp gets verified, or the drain gate (`schedule.rs` 1386-1391,
/// which refuses a hold whose pid is still unverified) never opens and the
/// hold's preload turn wedges the queue forever. Python makes the repeat start
/// watching the pid (`router.py` 1021-1026: `hold.pid = pid` then
/// `cv.notify_all()` "the idle worker starts watching the pid now"), and the
/// drain never waits on the pid at all (`router.py` 1400-1416).
///
/// The Core-level shape of "start watching": the repeat emits a `PidProbe` like
/// a fresh reserve does. Without it nothing verifies the stamped pid
/// (`actor/core_task.rs` only reports pids that are *gone*), the stamp keeps
/// `start_time_ticks` 0, and the hold stays `Booked` after its old's turn ends.
#[test]
fn a_repeat_with_a_live_pid_watches_the_pid_so_the_drain_is_not_wedged() {
    let mut driver = driver_co();
    // B stands on card 1 with a running turn, so the hold booked there waits
    // for it (R2.3) and stays `Booked`.
    let (b, _b_replica) = resident(driver.core_mut(), "B", cards(&[1]));
    let run = driver.join(b);

    // The first reserve books card 1 for job without a pid and waits.
    let (_t1, effects) = reserve_with_turn(&mut driver, &[1], "job", None);
    assert!(reserved(&effects).is_empty(), "the reserve awaits its answer");
    let booked = hold_on(&driver, 1);
    assert_eq!(driver.core().holds[&booked].state, HoldState::Booked);

    // The same holder's repeat names a live pid: it stamps the pid and starts
    // watching it (R2.2 step 6, `router.py` 1026), and answers its status once
    // the reading is in.
    let (_t2, effects) = reserve_with_turn(&mut driver, &[1], "job", Some(100));
    assert!(
        reserved(&effects).is_empty(),
        "the repeat parks on its pid's reading (R2.2 step 6)"
    );
    assert_eq!(
        driver.core().holds[&booked].pid,
        Some(PidIdentity {
            pid: 100,
            start_time_ticks: 0
        }),
        "the repeat stamps the pid unverified"
    );
    assert!(
        probes_pid(&effects, 100),
        "a repeat with a pid must watch it (the actor's probe), or the stamp is \
         never verified and the drain gate never opens (HIGH 2)"
    );
    let effects = liveness(&mut driver, 100, 5, true);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the hold is booked, not resident, so the repeat answers pending"
    );

    // The actor read the pid (the probe's answer): the stamp is verified now.
    liveness(&mut driver, 100, 5, true);
    assert_eq!(
        driver.core().holds[&booked].pid,
        Some(PidIdentity {
            pid: 100,
            start_time_ticks: 5
        }),
        "the reading verifies the stamped identity"
    );

    // B's turn ends: the drain is no longer held back by the running turn, and
    // with the verified pid the gate opens (R2.2 step 6), so the hold starts
    // draining instead of wedging the queue head forever.
    end_turn(&mut driver, run);
    let state = &driver.core().holds[&booked].state;
    assert!(
        !matches!(state, HoldState::Booked),
        "the verified pid lets the drain past the gate (HIGH 2), got {state:?}"
    );
}

/// The `ReserveAnswer` of a `Reply::Reserved`.
fn reserved_of(reply: Reply) -> ReserveAnswer {
    let Reply::Reserved { answer, .. } = reply else {
        panic!("a reserve answers with its booking, not {reply:?}");
    };
    answer
}

/// MEDIUM 3: an unreadable pid (no seam - `Router::spawn` runs with
/// `hardware: None`, and a reader error reads the same) is taken as alive, as
/// `_holder_alive`'s `OSError` arm (`router.py` 147-152), and the hold must
/// still drain. The probe's reading may not carry a start time, but that must
/// not leave the identity `start_time_ticks` 0 and wedge the drain gate
/// (`schedule.rs` 1386-1391): the reserve answers `ok`, not a wedged pending.
#[tokio::test(start_paused = true)]
async fn an_unreadable_pid_still_drains_its_hold() {
    let core = Core::new(Config {
        co_resident: true,
        ..Config::default()
    });
    // No seam at all: every pid is unreadable.
    let handle = Router::spawn(core, BTreeMap::new(), None, Hooks::logging());

    // Nothing stands on card 1, so once the (alive) reading lets the booking
    // stand the drain lands the hold at once and the POST answers `ok`.
    let turn = handle.ids().next_turn();
    let waiter = handle
        .reserve(turn, vec![1], "x".to_string(), Some(100))
        .expect("the bounded channel has room");
    drive().await;
    // The probe's reading (alive, unreadable) lands and verifies the stamp
    // enough for the drain to run; if the drain gate stayed shut on an
    // unverified `start_time_ticks` 0 the reserve would never earn its `ok`
    // (the wedged `pending` this probe was written against). `settle_reading`:
    // the answer arrives behind the probe's `spawn_blocking` round trip - the
    // read runs on the pool even with no seam, whose "no reading" is the
    // unreadable - and a parked `settle` lets the paused clock jump the
    // probe's bound while it waits (the guards in `common/readings.rs`);
    // spinning keeps the clock frozen and the answer lands on real time.
    let answer = reserved_of(settle_reading(waiter).await.expect("the reserve answers"));
    assert!(
        matches!(answer, ReserveAnswer::Ok),
        "an unreadable pid is alive and its hold drains (not a wedged pending): {answer:?}"
    );
    let _ = handle.stop().await.expect("the actor stops");
}

/// HIGH 1: a repeat `reserve` that names a DEAD pid. Python checks
/// `_holder_alive` for every reserve, repeat included, and refuses the dead one
/// with `400 "pid N is not running"` before anything changes - and the hold the
/// repeat stands on (reserved earlier with no pid) stays exactly as it was
/// (`router.py` 980-981; `_reap_holds` at L984 reaps only holds already
/// carrying a dead pid, never the one this refused repeat would have stamped).
///
/// The Core has no synchronous pid read, so the repeat parks for the reading
/// like a fresh booking does and answers from it: the 400 arrives on the
/// `PidLiveness`, the stamp the repeat left is taken back (`unstamp`), and the
/// hold is neither released nor reaped.
#[test]
fn a_repeat_with_a_dead_pid_is_refused_and_the_hold_remains() {
    let mut driver = driver_co();
    // job reserves card 1 with no pid: nothing stands on it, so the drain lands
    // it `Resident` in the same pass.
    let (_t, effects) = reserve_with_turn(&mut driver, &[1], "job", None);
    let booked = hold_on(&driver, 1);
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Ok)],
        "job holds card 1"
    );
    assert_eq!(driver.core().holds[&booked].state, HoldState::Resident);

    // A repeat naming a pid that is not running: it parks on the pid reading
    // and stamps the hold it repeats on provisionally, so nothing is answered
    // before the reading arrives.
    let (_t2, effects) = reserve_with_turn(&mut driver, &[1], "job", Some(99999));
    assert!(reserved(&effects).is_empty(), "the repeat parks on the pid reading");
    assert!(probes_pid(&effects, 99999), "the repeat watches the pid it named");

    // The reading says the pid is gone: the Python refuses it with a 400 naming
    // the pid, and the hold remains resident for job.
    let effects = liveness(&mut driver, 99999, 0, false);
    assert_eq!(
        reserved(&effects),
        vec![(
            HoldId(0),
            ReserveAnswer::Invalid {
                message: "pid 99999 is not running".to_string()
            }
        )],
        "a dead pid is refused before the repeat changes anything (`router.py` 980-981)"
    );
    assert_eq!(
        reserved_by(&driver, 1).as_deref(),
        Some("job"),
        "the refusal leaves the hold standing for job"
    );
    assert_eq!(
        driver.core().holds[&booked].state,
        HoldState::Resident,
        "the hold is not reaped by a pid this refused repeat should never have stamped"
    );
    assert_eq!(
        driver.core().holds[&booked].pid,
        None,
        "the stamp the refused repeat left is taken back (unstamp)"
    );
}

// ---- the parked repeat's answer through the actor (HIGH 1, blocker B3) -------
//
// A parked reserve is answered on a LATER event (the liveness reading, the
// window's `Tick`), and `Reply::Reserved` carries the reserve command's own
// turn, which `actor/core_task.rs`'s reply router routes through `by_turn`
// exactly as `Granted` and `Failed` are routed. Routing by the hold the reply
// names could not work for a repeat: the dead pid's refusal names no hold at
// all, and a repeat's covering hold may be one other reserves wait on too (a
// repeat books none). These three run the parked shapes end to end through a
// `RouterHandle`: each answer reaches its own waiter, and a `Reserved` whose
// turn has no waiter is dropped, never handed to another command.

/// B3, the dead-pid shape end to end: the 400 the refused repeat deserves
/// (`router.py` 980-981) must reach the repeat's own waiter. The refusal names
/// `NO_HOLD`, which is never a routing key, and over HTTP the handler waits its
/// answer bound out and answers 503 - so an answer that reaches no waiter is
/// the wrong status for the client that asked.
#[tokio::test(start_paused = true)]
async fn a_parked_repeat_with_a_dead_pid_is_refused_at_its_own_waiter() {
    // `ScriptedMachine` (no delay here): the refusal IS the reading, so the
    // repeat's wait must not park over the probe's bound - a probe the paused
    // clock timed out is the unreadable pid, taken as alive, and the answer
    // would come back `ok` instead of the 400. The slow-read variant below
    // runs the same shape on 150 ms reads.
    let machine = ScriptedMachine::with_read_delay(std::time::Duration::ZERO);
    let core = Core::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let handle = Router::spawn(core, BTreeMap::new(), Some(machine), Hooks::logging());

    // Card 1 is reserved for job with no pid: the drain lands it and the POST
    // answers `ok`.
    let turn = handle.ids().next_turn();
    let first = handle
        .reserve(turn, vec![1], "job".to_string(), None)
        .expect("the bounded channel has room");
    drive().await;
    let answer = reserved_of(settle(first).await.expect("the pid-less reserve answers"));
    assert!(matches!(answer, ReserveAnswer::Ok), "job holds card 1: {answer:?}");

    // The same holder repeats naming a process the reader cannot find: the
    // repeat parks on the reading, and the 400 comes back on ITS turn.
    // `settle_reading`: the wait rides the reading (the guards in
    // `common/readings.rs`) - a parked wait lets the paused clock jump the
    // probe's bound and answer the alive-unreadable pid instead of refusing.
    let turn = handle.ids().next_turn();
    let repeat = handle
        .reserve(turn, vec![1], "job".to_string(), Some(99999))
        .expect("the bounded channel has room");
    drive().await;
    let reply = reserved_of(settle_reading(repeat).await.expect("the refused repeat answers"));
    let _ = handle.stop().await.expect("the actor stops");
    assert!(
        matches!(
            &reply,
            ReserveAnswer::Invalid { message } if message == "pid 99999 is not running"
        ),
        "the dead-pid repeat is refused with the Python's 400 at its own waiter: {reply:?}"
    );
}

/// B3, the ordinary client retry: two parked repeats on one hold. The router
/// keyed a hold to ONE reserve (`by_hold.entry(hold).or_insert(turn)`), so the
/// second repeat's answer - naming the same covering hold - had no key and its
/// waiter hung. Routing by turn answers each repeat its own `ok`.
#[tokio::test(start_paused = true)]
async fn two_parked_repeats_on_one_hold_answer_their_own_waiters() {
    let machine = ScriptedMachine::with_read_delay(std::time::Duration::ZERO);
    machine.set_pid_identity(100, 5);
    let core = Core::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let handle = Router::spawn(core, BTreeMap::new(), Some(machine), Hooks::logging());

    // Card 1 reserved for job with no pid: resident and answered.
    let turn = handle.ids().next_turn();
    let first = handle
        .reserve(turn, vec![1], "job".to_string(), None)
        .expect("the bounded channel has room");
    drive().await;
    let answer = reserved_of(settle(first).await.expect("the pid-less reserve answers"));
    assert!(matches!(answer, ReserveAnswer::Ok), "job holds card 1: {answer:?}");

    // Two repeats naming the living pid: both park on the reading of the same
    // covering hold, so both answers ride the probes' readings. The answer
    // waits (the old parked `timeout`) let the paused clock jump the probes'
    // bound while it waited; `settle_reading` (the guards in
    // `common/readings.rs`) spins until the reads land on real time.
    let turn = handle.ids().next_turn();
    let one = handle
        .reserve(turn, vec![1], "job".to_string(), Some(100))
        .expect("the bounded channel has room");
    let turn = handle.ids().next_turn();
    let two = handle
        .reserve(turn, vec![1], "job".to_string(), Some(100))
        .expect("the bounded channel has room");
    drive().await;

    let one = reserved_of(settle_reading(one).await.expect("the repeat that parked first answers"));
    let two = reserved_of(
        settle_reading(two)
            .await
            .expect("the second repeat parked on the same hold gets its answer too"),
    );
    let _ = handle.stop().await.expect("the actor stops");
    assert!(
        matches!(one, ReserveAnswer::Ok),
        "the first repeat gets its own ok: {one:?}"
    );
    assert!(
        matches!(two, ReserveAnswer::Ok),
        "the second repeat gets its own ok: {two:?}"
    );
}

/// B3, the wrong-client shape: a repeat parks while a DIFFERENT reserve still
/// waits on the same covering hold. Routing by the hold handed the repeat's
/// answer to the OTHER reserve's waiter - a wrong answer to the wrong client,
/// worse than the bug being fixed - and hung the repeat's own waiter. Routing
/// by turn: the first reserve keeps waiting behind the running turn and the
/// repeat gets its own answer.
#[tokio::test(start_paused = true)]
async fn a_parked_repeat_answers_its_own_waiter_not_another_waiting_reserve() {
    let machine = ScriptedMachine::with_read_delay(std::time::Duration::ZERO);
    machine.set_pid_identity(100, 5);
    let mut core = Core::new(Config {
        co_resident: true,
        ..Config::default()
    });
    // B stands on card 1 and runs a turn, so the hold booked on that card waits
    // for it (R2.3) and its reserve stays parked past the reading.
    let (b, _b_replica) = resident(&mut core, "B", cards(&[1]));
    let handle = Router::spawn(core, BTreeMap::new(), Some(machine), Hooks::logging());

    let run = handle.ids().next_turn();
    let running = handle
        .join(run, b, true, false, None, String::new())
        .expect("the bounded channel has room");
    drive().await;
    settle(running).await.expect("B runs on card 1");

    // The first reserve books card 1 for job with a live pid: the reading lets
    // the booking stand, but the hold waits behind the running turn, so the
    // POST keeps waiting. The negative check below parks (the shape the
    // negative checks in `actor_pid.rs` keep): a probe whose bound the paused
    // clock jumped over reads alive exactly as the scripted live pid does, and
    // a booking behind the running turn is answered by neither - so there is
    // no reading's answer for the check to mistake, parked or not.
    let turn = handle.ids().next_turn();
    let mut first = handle
        .reserve(turn, vec![1], "job".to_string(), Some(100))
        .expect("the bounded channel has room");
    drive().await;
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(200), &mut first)
            .await
            .is_err(),
        "the first reserve still waits behind the running turn"
    );

    // The same holder repeats on the card with the same live pid: it parks, and
    // its reading answers pending (the hold is booked) on ITS turn.
    let turn = handle.ids().next_turn();
    let repeat = handle
        .reserve(turn, vec![1], "job".to_string(), Some(100))
        .expect("the bounded channel has room");
    drive().await;

    let early = tokio::time::timeout(std::time::Duration::from_millis(200), &mut first).await;
    // `settle_reading`: the repeat's answer IS its reading (the pending the
    // booked hold earns), and the wait must not park over the probe's bound
    // (the guards in `common/readings.rs`): the answer must reach the repeat's
    // waiter from the machine's read on real time, before the stop - and a
    // stop answers every waiter left, which is not this answer.
    let answer = reserved_of(settle_reading(repeat).await.expect("the repeat gets its own answer"));
    let _ = handle.stop().await.expect("the actor stops");
    assert!(
        early.is_err(),
        "the first reserve's waiter is not answered by the repeat's reading"
    );
    assert!(
        matches!(answer, ReserveAnswer::Pending),
        "the repeat's own answer is the pending the booked hold earns: {answer:?}"
    );
}

/// The flake pinned: [`a_parked_repeat_with_a_dead_pid_is_refused_at_its_own_waiter`]
/// run on a machine whose pid reads take 150 ms of REAL time on the
/// blocking-pool thread - what a loaded box does to every read (the same
/// shape `actor_pid.rs` pins for the pid-reuse beat). The refusal IS the
/// reading, so with the test's OLD waits (a parked `settle` on the repeat)
/// the wait parked while the read was still on the pool thread: whenever the
/// paused clock moves over the parked wait - the auto-advance the guard
/// comment in `common/readings.rs` describes, or any clock advance racing a
/// late-starting read under machine load - the probe dies at its
/// `PID_PROBE_WAIT` bound as the unreadable pid, which is ALIVE, and the
/// repeat is accepted where the machine says the pid is gone (the merged
/// actor_pid fix saw exactly this flip, deterministically, at 0.30 s of wall
/// time on the pre-guard shape). With the reading guards (spins, never
/// parks) the clock stays frozen while the wait spins, the 150 ms read
/// lands on real time however late the pool thread starts it, and the 400
/// arrives - the final assert proves the refusal came through a real read.
#[tokio::test(start_paused = true)]
async fn a_parked_dead_pid_repeat_with_slow_pid_reads_is_refused() {
    let machine = ScriptedMachine::with_read_delay(std::time::Duration::from_millis(150));
    let core = Core::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let handle = Router::spawn(core, BTreeMap::new(), Some(machine.clone()), Hooks::logging());

    // Card 1 is reserved for job with no pid: no reading stands between the
    // drain and the `ok`, so the plain `settle` is the right wait here.
    let turn = handle.ids().next_turn();
    let first = handle
        .reserve(turn, vec![1], "job".to_string(), None)
        .expect("the bounded channel has room");
    drive().await;
    let answer = reserved_of(settle(first).await.expect("the pid-less reserve answers"));
    assert!(matches!(answer, ReserveAnswer::Ok), "job holds card 1: {answer:?}");

    // The dead-pid repeat: the refusal IS the (slow) reading, so the wait
    // spins until the actor routes it instead of parking over the probe's
    // bound (the guards in `common/readings.rs`).
    let turn = handle.ids().next_turn();
    let repeat = handle
        .reserve(turn, vec![1], "job".to_string(), Some(99999))
        .expect("the bounded channel has room");
    drive().await;
    let reply = reserved_of(settle_reading(repeat).await.expect("the refused repeat answers"));
    let _ = handle.stop().await.expect("the actor stops");
    assert!(
        matches!(
            &reply,
            ReserveAnswer::Invalid { message } if message == "pid 99999 is not running"
        ),
        "the dead-pid repeat is refused with the Python's 400 through the slow read: {reply:?}"
    );
    assert!(
        machine.pid_reads() >= 1,
        "the refusal came through a real read, not a clock jump: {} reads",
        machine.pid_reads()
    );
}
