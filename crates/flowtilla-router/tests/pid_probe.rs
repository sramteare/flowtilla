//! The holder-pid probe at Core level (rule R2.2 step 6, R2.3, R2.7): a reserve
//! that named a pid books and parks, because the Core has no reader of its own,
//! and the reading it waits for is an effect it asks the actor to run -
//! [`Effect::PidProbe`] - whose answer comes back as
//! [`flowtilla_router::core::types::Event::PidLiveness`]. The actor's half (the
//! machine seam, the deadline, the holder beat) is ported in
//! `tests/actor_pid.rs`; what is pinned here is the effect and the identity it
//! carries.
//!
//! Python: `serve/router.py` `_holder_alive` (L147-152), which the reserve calls
//! under its lock at step 6 (`serve/router.py` L980-981) and `_reap_holds`
//! (L1158-1169) calls for every hold with a pid. The Python reads the process
//! inline; the Rust Core is pure, so R2.2's Rust shape makes the probe an effect
//! ("`PidProbe` is an input") and the holder beat the actor's watcher.
//!
//! The identity is the pid plus its start time (`PidIdentity`, `/proc/<pid>/stat`
//! field 22): a reserve names a pid, so what it stamps is unverified -
//! `start_time_ticks` 0, the "none" every id in `core/types.rs` uses - and the
//! reading fills the start time in (M2, R2.7).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::time::Instant;

use flowtilla_hw::hardware::PidIdentity;
use flowtilla_router::bounds::{HOLD_ANSWER_S, PID_PROBE_WAIT, QUEUE_DEADLINE};
use flowtilla_router::core::state::Config;
use flowtilla_router::core::types::{Effect, TurnState};
use flowtilla_router::driver::Driver;

mod common;

use common::{driver_co, reserve, reserved};

/// The pid probes an effect list asks for, as (identity, deadline), in order.
fn probes(effects: &[Effect]) -> Vec<(PidIdentity, Instant)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::PidProbe { identity, deadline } => Some((*identity, *deadline)),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .collect()
}

/// Python: adapted: the Python reads the holder inline (`_holder_alive`,
/// `serve/router.py` L980) and answers 400 at once; the Core parks the booking
/// and asks for the reading as an effect, so what is ported here is the ask
/// itself - the pid the reserve named, unverified, and the bound the probe runs
/// under (R2.2 step 6, M6: every wait is bounded).
#[test]
fn a_reserve_that_parks_for_a_pid_asks_for_its_reading() {
    let mut driver = driver_co();
    let now = driver.now();
    let effects = reserve(&mut driver, &[1], "seedvr2", Some(4242));
    assert!(
        reserved(&effects).is_empty(),
        "the answer waits for the reading, so nothing is answered yet: {effects:?}"
    );
    assert_eq!(
        probes(&effects),
        vec![(
            PidIdentity {
                pid: 4242,
                start_time_ticks: 0
            },
            now + PID_PROBE_WAIT
        )],
        "the probe names the pid the reserve named, unverified, under its bound"
    );
    assert_eq!(
        driver.core().holds.len(),
        1,
        "the booking stands while the reading is out (R2.2 step 10)"
    );
    assert!(
        !driver.core().pending.is_empty(),
        "the reserve waits for its holds (R2.5)"
    );
    assert_eq!(
        driver.core().holds.values().next().expect("the hold").pid,
        Some(PidIdentity {
            pid: 4242,
            start_time_ticks: 0
        }),
        "the hold carries the unverified identity the probe reads"
    );
}

/// A reserve with no pid reads no process: the reservation lasts until it is
/// released (`serve/router.py` L971, L980 - `pid is not None and ...`).
#[test]
fn a_reserve_with_no_pid_asks_for_no_reading() {
    let mut driver = driver_co();
    let effects = reserve(&mut driver, &[1], "seedvr2", None);
    assert!(probes(&effects).is_empty(), "no pid, no probe: {effects:?}");
    assert_eq!(driver.core().holds.len(), 1);
}

/// A refusal that answers at once asks for no reading either: nothing stands, so
/// there is no holder to watch (R2.2: all or nothing).
#[test]
fn a_refused_reserve_asks_for_no_reading() {
    let mut driver = Driver::new(Config::default()); // co-resident off: step 5
    let effects = reserve(&mut driver, &[1], "seedvr2", Some(4242));
    assert!(probes(&effects).is_empty(), "a refusal books nothing: {effects:?}");
    assert_eq!(reserved(&effects).len(), 1);
    assert!(driver.core().holds.is_empty());
}

/// The probe's deadline is the one `bounds.rs` names, and it is the bound the
/// actor's own read runs under (`PID_PROBE_WAIT`): a probe that overruns is
/// answered as the Python answers an unreadable pid, which is alive.
#[test]
fn the_probe_runs_under_its_bound() {
    let mut driver = driver_co();
    let now = driver.now();
    let effects = reserve(&mut driver, &[0, 1], "job", Some(7));
    let (_, deadline) = *probes(&effects).first().expect("the reserve that parks probes its pid");
    assert_eq!(deadline, now + PID_PROBE_WAIT);
    assert!(deadline > now, "the bound is in the future, or nothing is read");
}

/// A reserve that parks for a pid also stands its own bounds: the hold's preload
/// turn is queued with the queue's deadline (R2.3, M6) and the answer window is
/// armed for the POST (R2.5), so the probe is never the only thing keeping the
/// books alive.
#[test]
fn a_parked_reserve_stands_its_own_bounds() {
    let mut driver = driver_co();
    let now = driver.now();
    reserve(&mut driver, &[1], "job", Some(7));
    let turn = *driver.core().queue.front().expect("the preload turn");
    let TurnState::Queued { deadline, .. } = &driver.core().turns[&turn].state else {
        panic!("the hold's preload turn is queued");
    };
    assert_eq!(*deadline, now + QUEUE_DEADLINE);
    assert_eq!(
        driver
            .core()
            .pending
            .values()
            .next()
            .expect("the pending reply")
            .deadline,
        now + HOLD_ANSWER_S
    );
}
