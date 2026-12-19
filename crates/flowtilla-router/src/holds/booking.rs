//! The reserve: the checks in the Python's order and the booking they end in
//! (rule R2.2), and the pid liveness the reserve's own check waits on
//! (R2.2 step 6).
//!
//! Python: `Router.cards` reserve half (`serve/router.py` L957-1035). At Core
//! level `PidProbe` is an input (R2.2's Rust shape): a reserve that names a
//! pid cannot answer synchronously, so it parks - the booked hold is the
//! reservation's standing record, its `pid` carries the unobserved identity
//! (`start_time_ticks` 0: the "none" convention every id counter in
//! `core/types.rs` uses), and the answer is owed only when the
//! [`crate::core::types::Event::PidLiveness`] reading arrives or the answer
//! window runs out. Parking keeps the Python's order exactly: the pid answer
//! comes before the sleep gate, and the sleep gate before the stuck/held
//! scan, because none of them answer until the reading is in. A repeat books
//! nothing and still parks on its pid (R2.2 step 6 is a check on every
//! reserve, the repeat included: `serve/router.py` L980-981 sits before the
//! gates), so its ok/pending comes from the reading too - the Python's
//! repeat, whose reading was taken inline before the booking, never says a
//! card is reserved while the holder it named has already exited. The one
//! order the Core level gives up over a repeat is the order of the pid answer
//! with the gates it can read synchronously: the Python's dead pid wins over a
//! held/stuck/clashing refusal (it is checked first), the Core answers the
//! synchronous refusal before the reading is even asked for.

use std::collections::BTreeSet;
use std::time::Instant;

use flowtilla_hw::hardware::PidIdentity;

use crate::bounds::{PID_PROBE_WAIT, QUEUE_DEADLINE};
use crate::choice;
use crate::core::state::{Core, PendingReply, Replica};
use crate::core::types::{
    Card, Effect, Hold, HoldId, HoldState, ModelId, ReplicaState, Reply, Reserve, ReserveAnswer, Turn, TurnId,
    TurnKind, TurnState,
};
use crate::holds::reply::{self, NO_HOLD};
use crate::holds::state;

/// The message the Python raises when co-residency is off (R2.2 step 5).
///
/// Python: `serve/router.py` L982.
const CO_RESIDENT: &str = "reserved cards need the co-resident server option";

/// The message the Python raises for a pid that is not a positive whole
/// number (R2.2 step 3).
///
/// Python: `serve/router.py` L969.
const BAD_PID: &str = "\"pid\": the holder's process, a positive whole number";

/// The message the Python raises for a blank holder (R2.2 step 2).
///
/// Python: `serve/router.py` L964.
const BAD_HOLDER: &str = "\"holder\": the name of the work that takes the cards";

/// The message the Python raises while the GPU control is held (R2.2 step 7).
///
/// Python: `serve/router.py` L986.
const GPU_CONTROL: &str = "GPU control is held; POST /wake before reserving cards";

/// A card reservation (rule R2.2): the checks in order, then the hold and its
/// preload turn - or the refusal, which books nothing (all or nothing).
pub(crate) fn reserve(core: &mut Core, reserve: &Reserve, now: Instant) -> Vec<Effect> {
    // Steps 1-4 are the HTTP layer's (6b): what arrives is the typed command;
    // the core guards for itself what it reads of it.
    let name = reserve.holder.trim();
    if name.is_empty() {
        return refused(
            reserve.turn,
            ReserveAnswer::Invalid {
                message: BAD_HOLDER.to_string(),
            },
        );
    }
    // Step 5 (R2.2): reserved cards need the co-resident server option.
    if !core.config.co_resident {
        return refused(
            reserve.turn,
            ReserveAnswer::Invalid {
                message: CO_RESIDENT.to_string(),
            },
        );
    }
    // Step 3's one typed case: 0 is no process.
    if reserve.pid == Some(0) {
        return refused(
            reserve.turn,
            ReserveAnswer::Invalid {
                message: BAD_PID.to_string(),
            },
        );
    }
    // Step 9's reading, computed before the booking so the hold stands for
    // exactly the cards no hold stands for yet.
    let wanted: BTreeSet<Card> = reserve.cards.iter().copied().collect();
    let covering: Vec<HoldId> = core
        .holds
        .iter()
        .filter(|(_, hold)| !hold.cards.is_disjoint(&wanted))
        .map(|(id, _)| *id)
        .collect();
    let standing: BTreeSet<Card> = covering
        .iter()
        .filter_map(|id| core.holds.get(id))
        .flat_map(|hold| hold.cards.iter().copied())
        .collect();
    let fresh: Vec<Card> = reserve
        .cards
        .iter()
        .copied()
        .filter(|card| !standing.contains(card))
        .collect();
    // Steps 7-11 wait behind step 6 for a reserve that names a pid: the pid's
    // reading cannot be had synchronously, so the booking is provisional (the
    // hold is the reservation's standing record) and the answer is owed only
    // when the reading arrives (R2.2's Rust shape: "`PidProbe` is an input").
    // The provisional booking applies NONE of step 10's side effects: clearing
    // `card_errors` and ending the picks over the fresh cards belong to the
    // moment the booking actually stands (`pid_liveness`'s `step_ten`), exactly
    // as Python clears them only inside the booking branch at L1000-1014, once
    // `_holder_alive`, `other`, `stuck` and `clash` have all cleared. A reserve
    // that named a pid but meets a held / stuck / clashing card is refused on
    // the reading and must leave those cards' `last_error` and the picks over
    // them untouched - all or nothing (the review's MEDIUM 4). The `held` /
    // `held_pid` / `stuck` gates are re-checked on the reading in `pid_liveness`.
    // A repeat reads its gates synchronously first and parks on the pid after
    // them (step 11 below): with nothing provisional to book there is no
    // standing record to take back, and the refusal the gates give is the one
    // the Python would reach had its `_holder_alive` said the holder runs.
    if let Some(pid) = reserve.pid {
        if !fresh.is_empty() {
            let (id, stamped) = book(core, &fresh, name, Some(unverified(pid)), &covering, now, false);
            wait(core, reserve, Some(id), stamped, &covering, name, now);
            return vec![probe(pid, now)];
        }
        // A pure repeat parks on the reading too, below the gates it can read:
        // its ok/pending is owed only once the pid is known to run (R2.2 step 6
        // is a check on every reserve, `serve/router.py` L980-981).
    }
    // Step 7 (R2.2): the GPU control is held while a model is externally
    // asleep or an ownership transition is under way.
    if core.sleep.external_sleep.is_some() || core.sleep.op.is_some() {
        return refused(
            reserve.turn,
            ReserveAnswer::ModelBusy {
                message: GPU_CONTROL.to_string(),
            },
        );
    }
    // The reap (step 8) rides the liveness events at Core level (task 9d):
    // the core has no synchronous read.
    // Steps 9-11: refuse in the answer precedence `held`, `held_pid`, `stuck`.
    if let Some(other) = covering.iter().find_map(|id| {
        core.holds
            .get(id)
            .filter(|hold| hold.holder != name)
            .map(|hold| hold.holder.clone())
    }) {
        return refused(reserve.turn, ReserveAnswer::Held(other));
    }
    if let Some(pid) = reserve.pid {
        let clash = covering.iter().find_map(|id| {
            core.holds
                .get(id)
                .filter(|hold| hold.holder == name)
                .and_then(|hold| hold.pid)
                .filter(|recorded| recorded.pid != pid)
                .map(|recorded| recorded.pid)
        });
        if let Some(clash) = clash {
            return refused(reserve.turn, ReserveAnswer::HeldPid(clash));
        }
    }
    let stuck = stuck_models(core, &wanted);
    if !stuck.is_empty() {
        return refused(reserve.turn, ReserveAnswer::Stuck(stuck));
    }
    if !fresh.is_empty() {
        // Step 10 (the pid-less path): the hold, its preload turn, and its
        // side effects. The gates above have just cleared, so the booking
        // applies the `card_errors` clear and the pick ends now - the Python
        // does the same inside the booking branch (`serve/router.py` 1001-1014).
        let (id, stamped) = book(core, &fresh, name, None, &covering, now, true);
        wait(core, reserve, Some(id), stamped, &covering, name, now);
        return Vec::new();
    }
    // Step 11's repeat branch.
    step_eleven(core, reserve, name, &covering, now)
}

/// Step 11's repeat branch (R2.2): every covering hold of the holder takes the
/// pid, and the answer is ok when all of them are resident, pending otherwise -
/// once step 6's reading is in. The reserve also starts watching the pid, as the
/// Python's repeat does (`serve/router.py` 1023-1026: `hold.pid = pid` then
/// `cv.notify_all()` "the idle worker starts watching the pid now"). Without the
/// watch the stamped identity is never read - the holder beat only reports pids
/// that are *gone* - so a booked/draining hold keeps `start_time_ticks` 0 and the
/// drain gate (`schedule::hold_drain`, R2.2 step 6) refuses to drain it for ever,
/// wedging its preload turn at the head of the queue. The probe makes the reading
/// arrive and verify the stamp, which is what the gate waits for (the review's
/// HIGH 2; the drain itself never gates on the pid, so an unreadable reading - see
/// `actor::core_task::spawn_pid_probe` - also lets it through).
///
/// Step 6 is a check on every reserve the Python makes, the repeat included
/// (`serve/router.py` L980-981: `_holder_alive` sits above the gates, and a pid
/// that is not running is refused before anything is stamped), so a repeat that
/// names a pid cannot call a card reserved on the strength of a process it has
/// not read either: it parks on the reading exactly as a fresh booking does. The
/// stamp it leaves meanwhile is provisional and rides the pending reply's
/// `stamped` record, so the dead reading takes every bit of it back (`unstamp`,
/// `pid_liveness`) and the hold the repeat only repeated on keeps the pid it
/// carried and the state it was in - the review's HIGH 1: answering `ok` first
/// and letting the holder beat read the stamped pid gone freed cards the POST had
/// just called reserved.
fn step_eleven(core: &mut Core, reserve: &Reserve, name: &str, covering: &[HoldId], now: Instant) -> Vec<Effect> {
    let watched = reserve.pid;
    let stamped = match watched {
        Some(pid) => stamp_covers(core, covering, name, unverified(pid)),
        None => Vec::new(),
    };
    if let Some(pid) = watched {
        // The standing holds this repeat waits on are its covering ones: an
        // empty `covering` - a typed reserve with no cards, which the HTTP layer
        // never forwards (`card_numbers` refuses the empty list, `serve/router.py`
        // L105-106) - has no hold to park on, and a pending reply without one is
        // the M9 `PendingHoldGone`, so it answers on the spot like the pid-less
        // repeat below.
        if !covering.is_empty() {
            wait(core, reserve, None, stamped, covering, name, now);
            return vec![probe(pid, now)];
        }
    }
    let answer = repeat_answer(core, covering);
    let mut effects = vec![Effect::Reply(Reply::Reserved {
        turn: reserve.turn,
        hold: covering.first().copied().unwrap_or(NO_HOLD),
        answer,
    })];
    if let Some(pid) = watched {
        effects.push(probe(pid, now));
    }
    effects
}

/// The repeat's own answer (R2.2 step 11): `ok` when every covering hold is
/// resident, `pending` otherwise. The pid reading and the R2.5 window both make
/// it from the states the covering holds are in now.
fn repeat_answer(core: &Core, covering: &[HoldId]) -> ReserveAnswer {
    let all_resident = covering
        .iter()
        .all(|id| core.holds.get(id).is_some_and(|hold| hold.state == HoldState::Resident));
    if all_resident {
        ReserveAnswer::Ok
    } else {
        ReserveAnswer::Pending
    }
}

/// A pid liveness reading (rule R2.2 step 6, R2.7): the reserve that parked
/// on its pid answers now - a booking with the gates it deferred, a repeat with
/// the ok/pending the Python's step 11 gives it - and a reading of
/// `alive: false` also reaps every other hold the identity stands for (task 9d:
/// the dead holder's whole cards go, and the reserves that waited on them answer
/// `released` naming the reaping, R2.5). A reading of a verified identity that
/// no longer matches names a reused pid: it verifies and reaps nothing.
pub(crate) fn pid_liveness(core: &mut Core, identity: PidIdentity, alive: bool, _now: Instant) -> Vec<Effect> {
    let waiting: Vec<HoldId> = core
        .holds
        .iter()
        .filter(|(_, hold)| {
            hold.pid
                .is_some_and(|recorded| recorded.pid == identity.pid && recorded.start_time_ticks == 0)
        })
        .map(|(id, _)| *id)
        .collect();
    // The repeats parked on this pid's reading (R2.2 steps 6 and 11).
    let repeats: Vec<(TurnId, PendingReply)> = parked_repeats(core, identity.pid);
    if !alive {
        // Step 6's reading, then the reap (R2.7): the reserve that parked on
        // this pid is refused its booking, and every hold the reading still
        // finds standing - the stamped-but-not-parked pid of a repeat, the
        // verified pid of a booked one, the same identity or none yet read -
        // is reaped (task 9d, rule R2.7: `_reap_holds`).
        let parked: Vec<(TurnId, PendingReply)> = core
            .pending
            .iter()
            .filter(|(_, pending)| pending.booked.is_some())
            .filter(|(_, pending)| pending.holds.iter().any(|id| waiting.contains(id)))
            .map(|(turn, pending)| (*turn, pending.clone()))
            .collect();
        let mut effects = Vec::new();
        for (turn, pending) in parked {
            // A holder that has already exited keeps no cards: the refusal
            // ends with nothing booked (all or nothing, R2.2). The booking's
            // stamps go back first, so the reap below follows only the pids
            // of bookings that stood (the fuzz's FIX-14 finding).
            core.pending.remove(&turn);
            unstamp(core, &pending);
            let booked = pending.booked;
            effects.push(Effect::Reply(Reply::Reserved {
                turn,
                hold: booked.unwrap_or(NO_HOLD),
                answer: ReserveAnswer::Invalid {
                    message: format!("pid {} is not running", identity.pid),
                },
            }));
            if let Some(booked) = booked {
                let _ = state::hold_to(core, booked, HoldState::Released, None, &mut effects);
            }
        }
        effects.extend(refuse_repeats(core, &repeats, identity.pid));
        // The reaped holds answer their waiting reserves `released` (R2.5);
        // the refused ones are gone, so this reaps the standing rest.
        effects.extend(crate::holds::reap::reap_identity(core, identity));
        return effects;
    }
    if waiting.is_empty() && repeats.is_empty() {
        return Vec::new();
    }
    let parked: Vec<(TurnId, PendingReply)> = core
        .pending
        .iter()
        .filter(|(_, pending)| pending.booked.is_some())
        .filter(|(_, pending)| pending.holds.iter().any(|id| waiting.contains(id)))
        .map(|(turn, pending)| (*turn, pending.clone()))
        .collect();
    let mut effects = Vec::new();
    for id in &waiting {
        if let Some(hold) = core.holds.get_mut(id) {
            hold.pid = Some(identity); // the reading confirms the process (M2)
        }
    }
    for (turn, pending) in parked {
        // The reading is in: the rest of the checks follow the Python's order
        // (step 7, then step 9), each refusal taking the standing record with
        // it so the 409 books nothing.
        if core.sleep.external_sleep.is_some() || core.sleep.op.is_some() {
            core.pending.remove(&turn);
            effects.push(answer_of(
                turn,
                &pending,
                ReserveAnswer::ModelBusy {
                    message: GPU_CONTROL.to_string(),
                },
            ));
            unbook(core, &pending, &mut effects);
            unstamp(core, &pending);
            continue;
        }
        if let Some(other) = covering_other(core, &pending) {
            core.pending.remove(&turn);
            effects.push(answer_of(turn, &pending, ReserveAnswer::Held(other)));
            unbook(core, &pending, &mut effects);
            unstamp(core, &pending);
            continue;
        }
        if let Some(clash) = covering_clash(core, &pending, identity.pid) {
            core.pending.remove(&turn);
            effects.push(answer_of(turn, &pending, ReserveAnswer::HeldPid(clash)));
            unbook(core, &pending, &mut effects);
            unstamp(core, &pending);
            continue;
        }
        let wanted: BTreeSet<Card> = pending.cards.iter().copied().collect();
        let stuck = stuck_models(core, &wanted);
        if !stuck.is_empty() {
            core.pending.remove(&turn);
            effects.push(answer_of(turn, &pending, ReserveAnswer::Stuck(stuck)));
            unbook(core, &pending, &mut effects);
            unstamp(core, &pending);
            continue;
        }
        // The booking stands: its step 10 side effects belong to the moment
        // the gates cleared. The await keeps running (R2.5).
        if let Some(booked) = pending.booked {
            step_ten(core, booked, &pending, identity);
        }
    }
    effects.extend(answer_repeats(core, &repeats));
    effects
}

/// The repeats parked on a pid's reading (R2.2 steps 6 and 11): a repeat books
/// nothing, so what ties it to the pid is the stamp it left on the holds it
/// repeats on, read or unread - a stamp an earlier reading verified is the same
/// process. They are answered on their own and never by the booking's walk
/// (`pid_liveness`): with nothing booked there is nothing to `step_ten`, nothing
/// to `unbook`, and no deferred gate left to re-check, because the gates a repeat
/// has were read synchronously before it parked.
fn parked_repeats(core: &Core, pid: u32) -> Vec<(TurnId, PendingReply)> {
    core.pending
        .iter()
        .filter(|(_, pending)| pending.booked.is_none())
        .filter(|(_, pending)| {
            pending.holds.iter().any(|id| {
                core.holds
                    .get(id)
                    .is_some_and(|hold| hold.pid.is_some_and(|recorded| recorded.pid == pid))
            })
        })
        .map(|(turn, pending)| (*turn, pending.clone()))
        .collect()
}

/// The dead reading of a parked repeat: the Python refuses it before anything is
/// booked (`serve/router.py` 980-981: the `ValueError` is raised above the
/// stamping), so the refusal has nothing to take back but the pids its own stamp
/// changed and nothing to release - the hold it repeated on keeps the pid it
/// carried and the state it was in, and the answer names no hold (the review's
/// HIGH 1).
fn refuse_repeats(core: &mut Core, repeats: &[(TurnId, PendingReply)], pid: u32) -> Vec<Effect> {
    let mut effects = Vec::new();
    for (turn, pending) in repeats {
        core.pending.remove(turn);
        unstamp(core, pending);
        effects.push(Effect::Reply(Reply::Reserved {
            turn: *turn,
            hold: NO_HOLD,
            answer: ReserveAnswer::Invalid {
                message: format!("pid {pid} is not running"),
            },
        }));
    }
    effects
}

/// The living reading of a parked repeat: its answer is the Python's step 11 one,
/// made now of the states the holds it repeats on are in - `ok` when all of them
/// are resident, `pending` otherwise - and the stamp the reading confirmed stands
/// (R2.2 step 6 read the holder before the answer, as the Python's `_holder_alive`
/// did).
fn answer_repeats(core: &mut Core, repeats: &[(TurnId, PendingReply)]) -> Vec<Effect> {
    let mut effects = Vec::new();
    for (turn, pending) in repeats {
        core.pending.remove(turn);
        effects.push(answer_of(*turn, pending, repeat_answer(core, &pending.holds)));
    }
    effects
}

/// The side effects of step 10, taken when a parked booking's gates cleared:
/// the `card_errors` of the fresh cards clear, the covering holds take the
/// confirmed identity, and the picks on the fresh cards go (R1.9).
fn step_ten(core: &mut Core, booked: HoldId, pending: &PendingReply, identity: PidIdentity) {
    let Some(fresh) = core.holds.get(&booked).map(|hold| hold.cards.clone()) else {
        return;
    };
    for card in &fresh {
        core.card_errors.remove(card);
    }
    for id in pending.holds.iter().skip(1) {
        if let Some(hold) = core.holds.get_mut(id) {
            hold.pid = Some(identity);
        }
    }
    end_picks(core, &fresh);
}

/// The covering holds of a parked reserve, the booked one excluded.
fn covering_other(core: &Core, pending: &PendingReply) -> Option<String> {
    pending.holds.iter().skip(1).find_map(|id| {
        core.holds
            .get(id)
            .filter(|hold| hold.holder != pending.holder)
            .map(|hold| hold.holder.clone())
    })
}

/// A covering hold of the reserve's own holder that carries a different pid
/// than the reserve's (R2.2 step 9).
fn covering_clash(core: &Core, pending: &PendingReply, pid: u32) -> Option<u32> {
    pending.holds.iter().skip(1).find_map(|id| {
        core.holds
            .get(id)
            .filter(|hold| hold.holder == pending.holder)
            .and_then(|hold| hold.pid)
            .filter(|recorded| recorded.pid != pid)
            .map(|recorded| recorded.pid)
    })
}

/// The refusal's reply for a parked reserve, answered on its own turn.
fn answer_of(turn: TurnId, pending: &PendingReply, answer: ReserveAnswer) -> Effect {
    Effect::Reply(Reply::Reserved {
        turn,
        hold: pending.holds.first().copied().unwrap_or(NO_HOLD),
        answer,
    })
}

/// The standing record of a refused parked reservation goes the way a release
/// takes it (R2.2 step 11's rule for a reserve that answers 409). A repeat
/// booked nothing (`booked` is `None`), so there is nothing to take back: the
/// holds it parked on belong to the bookings that made them.
fn unbook(core: &mut Core, pending: &PendingReply, effects: &mut Vec<Effect>) {
    if let Some(booked) = pending.booked {
        let _ = state::hold_to(core, booked, HoldState::Released, None, effects);
    }
}

/// A refusal takes the booking's stamps back: `pending.stamped` names the
/// covering holds the booking stamped at `book` time - the ones its stamp
/// changed from carrying no pid (an alive reading has just confirmed them) -
/// and they go back to carrying no pid, so a death reading of the refused
/// reserve's pid follows only the processes a booking actually stood for (R2.2:
/// all or nothing, the fuzz's FIX-14 finding - a refused reserve that left its
/// pid on another booking's hold handed that hold to the wrong process's reap).
/// A covering hold that already carried the same unverified pid before the
/// booking, or another holder's, is not in the record: the booking changed
/// nothing there, and the refusal leaves that stamp alone (followups "14fix").
fn unstamp(core: &mut Core, pending: &PendingReply) {
    for id in &pending.stamped {
        if let Some(hold) = core.holds.get_mut(id) {
            hold.pid = None;
        }
    }
}

/// The identity of a pid whose liveness has not been read yet: `start_time_ticks`
/// 0, the "none" of the identity (M2, R2.2 steps 3 and 6).
fn unverified(pid: u32) -> PidIdentity {
    PidIdentity {
        pid,
        start_time_ticks: 0,
    }
}

/// The ask for the reading a parked reserve waits for (R2.2 step 6): the pid the
/// reserve named, unverified, under [`PID_PROBE_WAIT`] - the bound the actor runs
/// the read under, past which the reading is taken for the Python's unreadable
/// pid and so for a living one (`_holder_alive`'s `OSError` arm,
/// `serve/router.py` L147-152).
fn probe(pid: u32, now: Instant) -> Effect {
    Effect::PidProbe {
        identity: unverified(pid),
        deadline: now + PID_PROBE_WAIT,
    }
}

/// Step 10 (R2.2): the hold for the fresh cards, its preload turn queued like
/// any model's (R2.3), the `card_errors` of the fresh cards cleared, the
/// covering holds of the reserve's own holder taking the pid, and the picks on
/// the fresh cards ended (R1.9). The second half of the return is the covering
/// holds the stamp changed from carrying no pid - the ones a refusal takes back
/// ([`unstamp`]); a cover that already carried the same unverified pid is not
/// in it, because the booking changed nothing there (followups "14fix").
///
/// `apply_side_effects` gates the two effects the reservation owes the rest of
/// the system - clearing `card_errors` and ending the picks over the fresh
/// cards. They are applied only once the booking stands: for a pid-less reserve
/// the synchronous gates have just cleared so the booking passes `true`, while a
/// reserve that parked on a pid passes `false` and lets [`step_ten`] run them
/// when the reading accepts it. A parked reserve that the reading then refuses is
/// taken back whole (`unbook` + [`unstamp`]), so it must not have cleared or
/// ended anything in the meantime (R2.2 all or nothing, the review's MEDIUM 4).
fn book(
    core: &mut Core,
    fresh: &[Card],
    name: &str,
    pid: Option<PidIdentity>,
    covering: &[HoldId],
    now: Instant,
    apply_side_effects: bool,
) -> (HoldId, Vec<HoldId>) {
    let id = core.next_hold();
    let model = core.next_model();
    let turn = core.next_turn();
    if apply_side_effects {
        for card in fresh {
            core.card_errors.remove(card);
        }
    }
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::HoldTurn,
            holds: false,
            own_generation: false,
            state: TurnState::Queued {
                at: now,
                deadline: now + QUEUE_DEADLINE,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    core.queue.push_back(turn);
    core.holds.insert(
        id,
        Hold {
            model,
            holder: name.to_string(),
            pid,
            cards: fresh.iter().copied().collect(),
            state: HoldState::Booked,
            reason: None,
            turn,
            drain: None,
        },
    );
    let stamped = pid.map_or_else(Vec::new, |identity| stamp_covers(core, covering, name, identity));
    if apply_side_effects {
        end_picks(core, &fresh.iter().copied().collect());
    }
    (id, stamped)
}

/// The pid a reserve names goes on the covering holds of its own holder that
/// carry no identity yet - never a hold of a card the reserve does not cover
/// (R2.2 step 10, FIX-10 E / FIX-12 B), never another holder's hold and never
/// one with a pid of its own: a reserve that a deferred check refuses must write
/// nothing on a hold it never booked - not even a pid, which a death reading
/// would follow (R2.2: all or nothing, the fuzz's FIX-14 finding). A cover that
/// already carries the same unverified pid takes the stamp as a no-op and is not
/// recorded: the booking changed nothing there, so a refusal leaves that stamp
/// alone (followups "14fix"). The return is what a refusal takes back
/// ([`unstamp`]): the holds whose pid the stamp changed from none. Both paths
/// that park on a pid stamp this way - the provisional booking ([`book`]) and
/// the repeat that books nothing (R2.2 step 11).
fn stamp_covers(core: &mut Core, covering: &[HoldId], name: &str, identity: PidIdentity) -> Vec<HoldId> {
    let mut stamped: Vec<HoldId> = Vec::new();
    for hold_id in covering {
        if let Some(hold) = core.holds.get_mut(hold_id) {
            if hold.holder == name && hold.pid.is_none_or(|recorded| recorded == unverified(identity.pid)) {
                if hold.pid.is_none() {
                    stamped.push(*hold_id);
                }
                hold.pid = Some(identity);
            }
        }
    }
    stamped
}

/// A card of its pick is held: the model picks again (rule R1.9, R2.2 step 10;
/// the re-pick itself is the scheduling run's). Every pick whose placement
/// touches a freshly booked card ends through R1.9's one setter
/// ([`crate::choice::end_choice`]), so a pick cannot outlive the card it chose
/// (`serve/router.py` L1012-1014).
fn end_picks(core: &mut Core, fresh: &BTreeSet<Card>) {
    let keep: Vec<(ModelId, bool)> = core
        .choice
        .iter()
        .map(|(model, placement)| {
            let untouched = core
                .placements
                .get(placement)
                .and_then(|entry| entry.cards.as_ref())
                .is_none_or(|cards| cards.is_disjoint(fresh));
            (*model, untouched)
        })
        .collect();
    for (model, untouched) in keep {
        if !untouched {
            choice::end_choice(core, model);
        }
    }
}

/// Step 9's `stuck` (R2.2): the wanted models - the residents plus the running
/// swap's olds, no holds - that have a replica standing on a wanted card the
/// router cannot end. The names come in wanted order, without repeats, as the
/// Python's `dict.fromkeys` keeps them.
///
/// The Core has no engine-capability field yet: `ReplicaState::Stuck`, the
/// state that says the engine cannot be ended (design.md §4.1, rule S1), is
/// what "an engine without `unload`" reads as at Core level (see the report;
/// `Capabilities::can_unload` of `flowtilla-engine` has no Core home).
fn stuck_models(core: &Core, wanted: &BTreeSet<Card>) -> Vec<String> {
    let mut models: Vec<ModelId> = core.residents.clone();
    if let Some(swap) = &core.swap {
        models.extend(swap.olds.iter().copied());
    }
    let mut names: Vec<String> = Vec::new();
    for model in models {
        let Some(entry) = core.models.get(&model) else {
            continue; // a resident hold is not a model and cannot be stuck (R2.1)
        };
        let cannot = entry.replicas.iter().any(|replica| {
            core.replicas.get(replica).is_some_and(|replica| {
                replica_cannot_end(replica) && replica.cards.as_ref().is_some_and(|cards| !cards.is_disjoint(wanted))
            })
        });
        if cannot && !names.contains(&entry.name) {
            names.push(entry.name.clone());
        }
    }
    names
}

/// True where the engine cannot be ended on a card the hold needs (R2.2 step
/// 9, `_cannot_end` `serve/router.py` L1182-1190): the state that says the
/// engine survived every means of ending it.
///
/// One source for both readers of the question: the reserve's `stuck` scan and
/// the drain's guard (R2.4 step 2), so a model that cannot be ended is refused
/// the same way wherever it is met.
pub(crate) fn replica_cannot_end(replica: &Replica) -> bool {
    matches!(replica.state, ReplicaState::Stuck { .. })
}

/// Register the awaited answer (R2.5): the booked hold first, then the
/// covering ones, and arm the actor's `Tick` for the end of the window. The
/// covering holds the booking stamped ride along, so a refusal takes exactly
/// those back ([`unstamp`]). A repeat parks with no booked hold (`booked` is
/// `None`) and its covering holds alone: it waits for the reading without
/// booking, so a refusal takes nothing but those stamps back.
fn wait(
    core: &mut Core,
    reserve: &Reserve,
    booked: Option<HoldId>,
    stamped: Vec<HoldId>,
    covering: &[HoldId],
    name: &str,
    now: Instant,
) {
    let deadline = now + reply::answer_window();
    let mut holds = booked.into_iter().collect::<Vec<_>>();
    holds.extend(covering.iter().copied());
    core.pending.insert(
        reserve.turn,
        PendingReply {
            holds,
            booked,
            cards: reserve.cards.clone(), // the cards the reserve asked for (R2.5)
            holder: name.to_string(),
            deadline,
            stamped,
        },
    );
    reply::arm(core, now, deadline);
}

/// The refusal of a check that answers on the spot (R2.2 step 11): nothing
/// stands for anything, so the reply names no hold (id 0 is never handed out)
/// and reaches its waiter on the reserve command's own turn.
fn refused(turn: TurnId, answer: ReserveAnswer) -> Vec<Effect> {
    vec![Effect::Reply(Reply::Reserved {
        turn,
        hold: NO_HOLD,
        answer,
    })]
}
