//! The drain of a booked hold (rule R2.4): the steps the worker runs once the
//! hold's preload turn reaches the head of the queue and no old turn runs - the
//! parked copies on its cards end first (R3.6), the residents on them end one at
//! a time (S1, as olds), and the hold lands `Resident` once they are out or is
//! released `Failed` with the reason when one cannot be ended.
//!
//! Python: the `CardHold` arms of `Router._run` (`serve/router.py` L1378-1416) and
//! `Router._swap` (L1446-1528), with `_end_parked_on` (L1582-1595) and
//! `_release_failed_hold` (L1125-1136).
//!
//! ## Why this is not a `Core::swap`
//!
//! R2.4's Rust shape names `E DrainStart(hold) -> X EvictParked{cards},
//! Park|SwapOut{replica, op}`, and the swap under way is where a Rust router
//! keeps "the olds are ending". A hold cannot be that swap's target: the
//! invariant `SwapTargetUnknown` (S2, M9) refuses a swap whose target is neither
//! a resident nor loading, and a hold is neither until it lands - R2.1 puts it in
//! `residents` only at `resident`, and a hold is not in `Core::models` so it can
//! carry no engine to load. The drain therefore opens the olds' endings itself,
//! through the one owner of them ([`crate::schedule::swap`]'s `open_ending`), and
//! its progress is read off the core rather than kept in a record:
//!
//! * the hold's own state (R2.1) is the record - `Booked` waiting, `Draining`
//!   under way, `Resident` landed, terminal over;
//! * the olds are recomputed every pass ([`olds`]), because an old leaves
//!   `residents` the moment its engine is out (S1 step 5);
//! * an old mid-ending is one whose engine carries an op, so the pass waits for
//!   its answer instead of opening a second;
//! * the bound is the op's own deadline (`OP_DEADLINE`, which
//!   `crate::core::dispatch`'s sweep reports as a failed `OpDone`): the Python's
//!   `DRAIN_FIFO_S` is an engine-side value (`bounds.rs`: "Values that belong to
//!   an engine"), and a bounded wait is what an op with a deadline is.
//!
//! No `Event` is added for it: the worker's commit is a step of the pass
//! (`crate::schedule::pass` runs once at the end of every event that can change a
//! decision), and an `Event::DrainStart` would need an actor-side caller to send
//! it - `src/actor*` is another run's - while the hold's `Booked -> Draining`
//! move ([`begin`]) is already the hook R2.3 names.

use std::collections::BTreeSet;
use std::time::Instant;

use crate::choice;
use crate::core::state::Core;
use crate::core::types::{
    Card, Cards, Effect, HoldDrain, HoldId, HoldState, ModelId, Outcome, ReplicaState, TurnState,
};
use crate::holds::booking::replica_cannot_end;
use crate::holds::state::hold_to;

/// The hold standing for `model`, if there is one (R2.1): a hold is its own type
/// and not a model, so its stand-in id is the only handle the queue, `residents`
/// and `current` have.
#[must_use]
pub(crate) fn hold_of(core: &Core, model: ModelId) -> Option<HoldId> {
    core.holds
        .iter()
        .find(|(_, hold)| hold.model == model)
        .map(|(id, _)| *id)
}

/// The cards a hold stands for (R2.1 `gpu_indices`), or `None` where it is gone.
#[must_use]
pub(crate) fn cards(core: &Core, id: HoldId) -> Option<BTreeSet<Card>> {
    core.holds.get(&id).map(|hold| hold.cards.clone())
}

/// The olds a hold's drain ends (rule R2.4 step 2, S5 read against the hold's own
/// cards): every non-hold resident whose cards clash with them, in residents
/// order.
///
/// `choice::conflicts` cannot read a hold: S6's `cards_of` answers `None` for a
/// model the core does not know, and a hold's stand-in is not in `Core::models`
/// (R2.1), so `None` would clash with every resident and the drain would end the
/// whole router. The cards are read here the way S6 reads them - the active
/// placement's, else every replica's own - so a hold ends the residents on ITS
/// cards and no other (`test_a_reserve_answers_while_an_unrelated_model_runs`).
#[must_use]
pub(crate) fn olds(core: &Core, id: HoldId) -> Vec<ModelId> {
    let Some(held) = cards(core, id) else {
        return Vec::new();
    };
    core.residents
        .iter()
        .copied()
        .filter(|old| hold_of(core, *old).is_none())
        .filter(|old| stands_on(core, *old, &held))
        .collect()
}

/// R2.3: an engine that stands on one of the hold's cards is loading, so the
/// drain waits. A load landing would put a non-hold resident on a card that is
/// no longer the router's - the invariant `ResidentOnHeldCard` (I4) - and the
/// Python's worker is one thread, inside `_swap` while a load runs, so no drain
/// starts alongside it (`serve/router.py` L1322-1416); at Core level the load is
/// an op in flight and this wait stands in for the thread. It is bounded by the
/// op's own deadline, which the sweep reports.
///
/// The drain's own endings are not loads: an `Unload` or a `Park` takes an engine
/// off a card, and the pass waits for them through [`ending`], so they hold the
/// drain back through that and not here.
#[must_use]
pub(crate) fn loading_on(core: &Core, held: &BTreeSet<Card>) -> bool {
    core.replicas.values().any(|replica| {
        stands_on_cards(replica.cards.as_ref(), held) && matches!(replica.state, ReplicaState::Loading { .. })
    })
}

/// Whether a set of cards - `None` where they are unknown, which S6 reads as
/// standing on every card - touches one of `held`.
fn stands_on_cards(cards: Option<&BTreeSet<Card>>, held: &BTreeSet<Card>) -> bool {
    match cards {
        Some(cards) => !cards.is_disjoint(held),
        None => true,
    }
}

/// Whether `model` stands on any of `held` - the drain's `_conflict` (`serve/router.py`
/// L1520-1521), which is `_clash` (L553-555, L100-102) over the hold's cards and the
/// model's: they intersect, or either is unknown. Unknown cards therefore clash with
/// every hold, and such a resident is an old the drain ends. `_holds` is a different
/// rule (L1330-1333: unknown = on no card) and is not this: Python reads it only for
/// `_cannot_end` and the parked copies' `_holds_own` ([`holds_own`]), never for a
/// swap's olds.
fn stands_on(core: &Core, model: ModelId, held: &BTreeSet<Card>) -> bool {
    match cards_of(core, model) {
        Some(cards) => !cards.is_disjoint(held),
        None => true,
    }
}

/// The cards `model` stands on, as S6 reads them: the active placement's, else the
/// union of its replicas' own, `None` where any is unknown.
fn cards_of(core: &Core, model: ModelId) -> Cards {
    let entry = core.models.get(&model)?;
    if let Some(placement) = entry.active {
        return core.placements.get(&placement).and_then(|one| one.cards.clone());
    }
    if entry.replicas.is_empty() {
        return None;
    }
    let mut cards = BTreeSet::new();
    for replica in &entry.replicas {
        cards.extend(core.replicas.get(replica)?.cards.as_ref()?.iter().copied());
    }
    Some(cards)
}

/// R2.4 step 2's guard, before anything is touched: the first old the hold cannot
/// end - a replica of it standing on one of its cards whose engine cannot be
/// ended, which at Core level is [`ReplicaState::Stuck`] (the Python's
/// `NoUnload`, the one state that says the engine has no `unload`).
///
/// The guard runs before step 1 on purpose: a hold that will fail over an old it
/// cannot end ends no parked copy
/// (`test_a_failing_hold_ends_no_parked_copy`).
#[must_use]
pub(crate) fn cannot_end(core: &Core, id: HoldId, olds: &[ModelId]) -> Option<Outcome> {
    let held = cards(core, id)?;
    let replica = olds.iter().copied().find_map(|old| {
        core.models.get(&old)?.replicas.iter().copied().find(|replica| {
            core.replicas
                .get(replica)
                .is_some_and(|entry| replica_cannot_end(entry) && holds_own(entry.cards.as_ref(), &held))
        })
    })?;
    Some(Outcome::EngineStuck {
        message: format!("{} cannot be ended (no unload)", crate::park::name(core, replica)),
    })
}

/// R2.3's commit: a `booked` hold becomes `draining`, its turn taken for the
/// drain. A hold already draining is left where it is (the pass runs once per
/// event and the drain may be mid-ending).
///
/// The commit also records the drain as it began (TM10b-2a): `now` and
/// `first_old`, the first of the olds in `residents` order - Python's swap dict
/// for a hold head, `{"from": olds[0].model if olds else None, "since":
/// time.time()}` (basalt @ 0db0a4faa serve/router.py 1548-1553), which the
/// `/metrics` swap block reads.
pub(crate) fn begin(core: &mut Core, id: HoldId, first_old: Option<ModelId>, now: Instant, effects: &mut Vec<Effect>) {
    let booked = core.holds.get(&id).is_some_and(|hold| hold.state == HoldState::Booked);
    if booked {
        // R2.1: `booked -> draining` is the one move the commit makes, and the
        // setter is the single source.
        let _ = hold_to(core, id, HoldState::Draining, None, effects);
        if let Some(hold) = core.holds.get_mut(&id) {
            if hold.state == HoldState::Draining {
                hold.drain = Some(HoldDrain {
                    since: now,
                    from: first_old,
                });
            }
        }
    }
}

/// R2.4 step 1 (rule R3.6): the parked copies standing on the held cards are
/// ended, each pool replica judged on its OWN cards, so one card ends one copy
/// and leaves the rest parked.
pub(crate) fn end_parked(core: &mut Core, id: HoldId, now: Instant, effects: &mut Vec<Effect>) {
    let Some(held) = cards(core, id) else {
        return;
    };
    crate::park::evict::end_parked_on(core, &held, now, effects);
}

/// R2.4 step 3's failure transaction: the head's pick ends - it did not load, so
/// the next try picks again (R1.9) - and the hold goes the way a release takes it
/// (`_release_failed_hold`), the reason standing on its cards in `card_errors`
/// and nothing in `errors` (FIX-10 B).
///
/// Only a hold still `booked` or `draining` can fail this way: one that is
/// resident keeps its cards, they are the holder's already, and one already
/// terminal - released or reaped while the drain ran - is over, so a newer hold
/// may stand on the same cards and neither its books nor its cards are touched.
/// The Python's `_fail_batch(head, ..)` is not here: the head's batch is the
/// hold's own preload turn, which the terminal move has already taken out of the
/// queue (R2.1), so there is nothing left to fail.
pub(crate) fn fail(core: &mut Core, id: HoldId, error: &Outcome, effects: &mut Vec<Effect>) {
    let Some((model, holder, held)) = core
        .holds
        .get(&id)
        .map(|hold| (hold.model, hold.holder.clone(), hold.cards.clone()))
    else {
        return;
    };
    choice::end_choice(core, model);
    let live = core
        .holds
        .get(&id)
        .is_some_and(|hold| matches!(hold.state, HoldState::Booked | HoldState::Draining));
    if !live {
        return;
    }
    let reason = format!("hold {holder}: {error}");
    let _ = hold_to(
        core,
        id,
        HoldState::Failed { reason: reason.clone() },
        Some(reason),
        effects,
    );
    effects.push(Effect::Log {
        line: format!("hold {holder} failed, cards [{}] released: {error}", listed(&held)),
    });
}

/// R2.4 step 3's success: the drain ended well, so the hold holds its cards.
///
/// `current = hold`, appended to `residents`, the pick spent, and the swap
/// counted: the Python's success path (`serve/router.py` L1400-1416) minus
/// `_round_up` and `_admit_residents`. R1.6's round-robin has no placement to
/// move past for a hold (R2.1: it is not in `Core::models`), and the admission is
/// the worker pass's next iteration, which `crate::schedule` runs because this
/// returns "decide again".
///
/// The hold's preload turn leaves with it. R2.4 step 3 says `_admit_residents()`
/// grants it, and T7's grant needs a resident engine to name - a hold has none -
/// so the turn is spent here instead: out of the queue and `Left`, the state
/// R2.1's own terminal move puts a hold's turn in. Leaving it queued would hold
/// the head of the queue, and with it every model behind it, for the life of the
/// hold (S4: the head alone decides).
pub(crate) fn land(core: &mut Core, id: HoldId, effects: &mut Vec<Effect>) {
    let Some((model, turn)) = core.holds.get(&id).map(|hold| (hold.model, hold.turn)) else {
        return;
    };
    let _ = hold_to(core, id, HoldState::Resident, None, effects);
    // The setter's settle can end the hold: R2.5's resident half answers
    // `released` when a card the reserve asked for is no longer stood for by a
    // resident hold of this holder, and a `failed`/`released` answer takes the
    // booked hold with it (R2.2 step 11). A hold that is gone or terminal keeps no
    // books - `finalize` has already taken its turn and its cards - so the books
    // below are for a hold that really landed.
    let landed = core
        .holds
        .get(&id)
        .is_some_and(|hold| hold.state == HoldState::Resident);
    if !landed {
        return;
    }
    if !core.residents.contains(&model) {
        core.residents.push(model);
    }
    core.current = Some(model);
    core.swaps += 1;
    choice::end_choice(core, model);
    core.queue.retain(|kept| *kept != turn);
    if let Some(entry) = core.turns.get_mut(&turn) {
        entry.state = TurnState::Left;
    }
}

/// Whether the drain must hold its ending off `old`: an ending is already under
/// way, or a turn still runs on one of its engines.
///
/// The first is S1 step 5's one-old-at-a-time: the engine carries an op, so the
/// pass waits for that answer rather than opening a second.
///
/// The second is R2.4 step 2's wait for the turns running on the cards: the
/// Python's ending never touches an engine a turn still holds. `swap_out` and
/// `evict` take the model's fifo first and wait on it (`Service._take_turn`,
/// `serve/service.py` L710-716, taken at L738 and L784), a `park` answers `busy`
/// while it is held (`Service.sleep` L846-847) and is retried, and `Router._run`
/// L1351 does not start the drain behind a running turn at all. At Core level the
/// wait is here: no ending opens while a turn of the old still runs on its engine.
/// The pass's own `running_by` check is not enough - a preload or a `/v1/load`
/// turn holds nothing (T1) so it is counted nowhere, yet it runs on its engine -
/// and ending the engine under it takes the replica out of `Resident` and leaves
/// the turn unresident, which is the invariant `RunningTurnNotResident`. The
/// turn's own end (`RequestEnded` or `Leave`) runs the pass again, and the drain
/// opens the ending then.
///
/// The read is A4's one gate, [`crate::core::transitions::may_end`], over the
/// old's replicas: an engine may not be ended while a turn runs on it (a preload
/// included) or an op stands on it.
#[must_use]
pub(crate) fn ending(core: &Core, old: ModelId) -> bool {
    let Some(entry) = core.models.get(&old) else {
        return false;
    };
    entry
        .replicas
        .iter()
        .any(|replica| !crate::core::transitions::may_end(core, *replica))
}

/// Whether the old is out without having ended: **every** engine of it is parked in
/// the books (S7, R3.2) or down, and at least one of them is parked - an old whose
/// engines are all gone is [`gone`]'s. `crate::schedule::swap::ended_old` takes the
/// ended ones - a Cold engine leaves `residents` on its own - and a parked engine
/// never does, so the drain folds this one itself (`serve/router.py` L1483-1487:
/// each old leaves `residents` as it goes).
///
/// A3-1 (PR #2 review, HIGH): a POOL's old is every one of its replicas (P1) and
/// the drain's endings run on them one at a time (`crate::schedule::swap`'s
/// `open_ending` picks `pool::next_up`), so the FIRST parked copy is not the old
/// out: Python parks every replica of the old before it removes the old from
/// `residents`, and a drain that read the first alone retired the old with another
/// replica of it still `Resident` on a card the hold had just taken - `land` then
/// made the hold `Resident` over an engine it owed nothing (the invariant
/// `OrphanResident`, and `ResidentOnHeldCard` as soon as the old is counted).
///
/// The rule is `crate::schedule::pool::all_parked_or_down`'s - a replica the core no
/// longer carries or that is `Cold` counts as down, `Parked` as parked, a model with
/// no replicas is not out - written here rather than reused because `holds::drain`
/// may not reach `schedule` (`tools/router-layers.toml`: a drain is not a
/// `Core::swap`, so the worker pass in `schedule` opens the olds' endings and owns
/// the fold; the same edge is why `core::invariants`'s `engine_up` writes
/// `pool::next_up`'s reading out too). The one conjunct more than that rule is the
/// branch's own: reading "every replica is parked or down" alone claims an old whose
/// engines are ALL gone here and `retire`s it, which leaves a dead resident standing
/// on a placement the hold has just taken and says no line for it (measured:
/// `active` stays `Some` and the "ended: its engine is gone" line goes), while
/// [`gone`] - "gone, **not parked**" - hands it to `end_gone`, which ends its
/// placement and its pick too.
///
/// Tests: `holds_drain_pool::a_hold_waits_for_the_last_replica_of_a_parked_pool_old`.
/// The swap's own old is [`crate::schedule::swap`]'s `out_old`, which reads the one
/// in `pool`.
#[must_use]
pub(crate) fn parked_out(core: &Core, old: ModelId) -> bool {
    if gone(core, old) {
        return false;
    }
    let Some(entry) = core.models.get(&old) else {
        return false;
    };
    !entry.replicas.is_empty()
        && entry.replicas.iter().all(|replica| {
            matches!(
                core.replicas.get(replica).map(|one| &one.state),
                None | Some(ReplicaState::Cold | ReplicaState::Parked { .. })
            )
        })
}

/// Whether the old is out without having ended because its engines are gone, not
/// parked: every replica is `Cold` (its process was observed gone - the fuzz's
/// `Event::ProcessExited`), dying (`Exiting`/`Killing`: QUIT or worse was sent and
/// the engine is on its way out), or one the core no longer carries. There is no
/// engine for the drain to end - no state an ending opens on - and no process it
/// would kill, so the drain ends the model at once
/// ([`crate::schedule::fail::end_gone`]) instead of landing the hold over it and
/// tripping `ResidentOnHeldCard` (I4). A live replica is not gone: the drain ends
/// it through its op as it always has.
#[must_use]
pub(crate) fn gone(core: &Core, old: ModelId) -> bool {
    core.models.get(&old).is_some_and(|entry| {
        entry.replicas.iter().all(|replica| {
            matches!(
                core.replicas.get(replica).map(|one| &one.state),
                None | Some(ReplicaState::Cold | ReplicaState::Exiting { .. } | ReplicaState::Killing { .. })
            )
        })
    })
}

/// R2.4 step 2's per-old fold on the drain's own path: an old whose engine is
/// parked is out, so it leaves `residents` and `current` becomes the last resident
/// left. The swap's own olds are `crate::schedule::swap::hand_back`'s.
pub(crate) fn retire(core: &mut Core, old: ModelId) {
    core.residents.retain(|kept| *kept != old);
    core.current = core.residents.last().copied();
}

/// The cards listed the way the Python's `f"cards {hold.gpu_indices}"` prints
/// them: sorted, comma separated, no trailing space.
fn listed(cards: &BTreeSet<Card>) -> String {
    cards.iter().map(Card::to_string).collect::<Vec<_>>().join(", ")
}

/// R3.6's `_holds_own` on one replica's own cards: a pool's copies are judged one
/// at a time, each on its OWN cards, so one card ends one copy and leaves the
/// rest parked. Unknown cards stand on no card.
fn holds_own(own: Option<&BTreeSet<Card>>, held: &BTreeSet<Card>) -> bool {
    own.is_some_and(|own| !own.is_disjoint(held))
}
