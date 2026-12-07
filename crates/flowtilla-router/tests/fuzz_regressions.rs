#![allow(clippy::expect_used)]

mod common;

use flowtilla_hw::hardware::PidIdentity;
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{Effect, Event, Generation, Join, ReplicaState, ReserveAnswer};
use flowtilla_router::driver::Driver;

use common::{driver_co, hold_on_card, placed, reserve, reserved, reserved_by, resident};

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
