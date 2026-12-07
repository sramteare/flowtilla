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

    // The same holder's repeat names a live pid: it answers pending (the hold is
    // not resident) and starts watching the pid (R2.2 step 6, `router.py` 1026).
    let (_t2, effects) = reserve_with_turn(&mut driver, &[1], "job", Some(100));
    assert_eq!(
        reserved(&effects),
        vec![(booked, ReserveAnswer::Pending)],
        "the hold is booked, not resident, so the repeat answers pending"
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
    // unverified `start_time_ticks` 0, the answer window runs out (the paused
    // clock jumps to it inside `settle`) and the reserve answers a wedged
    // `pending` instead of `ok`.
    let answer = reserved_of(settle(waiter).await.expect("the reserve answers"));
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
/// This asserts the Python's answer. It reproduces the divergence (the Core
/// answers `ok` now, then reaps the hold when the beat reads the stamped pid
/// gone) and is `#[ignore]`d: making it pass means parking a pid-bearing repeat
/// until the reading, which changes the immediate answer that
/// `holds_booking::a_repeat_reserve_takes_the_pid_and_answers_ok`,
/// `holds_booking::a_repeat_with_a_different_pid_names_the_pid_that_holds_it`
/// and `holds_review::an_overlapping_reserve_is_refused_and_a_repeat_returns_its_status`
/// pin - existing expected values this round must not change. See the report.
#[test]
#[ignore = "HIGH 1 STOP: fixing this parks a dead-pid repeat (Python 400), which changes existing expected values in a_repeat_reserve_takes_the_pid_and_answers_ok and friends"]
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

    // A repeat naming a pid that is not running: the Python refuses it with a
    // 400 naming the pid, and the hold remains resident for job.
    let (_t2, effects) = reserve_with_turn(&mut driver, &[1], "job", Some(99999));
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
}
