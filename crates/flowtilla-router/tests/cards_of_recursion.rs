//! `choice::cards_of` for a resident whose pick went stale (docs/followups.md,
//! #298 follow-up): a resident with a recorded pick and a held active
//! placement used to re-pick through `placement_of`, reading the other
//! residents back through `cards_of` until the stack overflowed. A resident
//! is now read on its active placement's cards, so the reads terminate.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_router::bounds::{QUEUE_DEADLINE, WORKER_BACKOFF_S};
use flowtilla_router::choice::{self, Reason};
use flowtilla_router::core::state::{Config, Placement, Replica};
use flowtilla_router::core::types::{
    Card, Hold, HoldId, HoldState, ModelId, PlacementId, ReplicaState, Turn, TurnKind, TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cards, cold_replica, registered_model};

/// A resident model, one placement per card in `cards`, standing on the
/// placement at `active` (if any) with a stale recorded pick at `choice`
/// (if any). Its engine is `Resident`; the stale pick is what a finished
/// load should have ended (rule R1.9), left behind by hand.
fn resident_with(
    driver: &mut Driver,
    name: &str,
    cards: &[Card],
    active: Option<usize>,
    choice: Option<usize>,
) -> (ModelId, Vec<PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let generation = core.next_generation();
    let mut placements = Vec::new();
    for card in cards {
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            Placement {
                group: 0,
                cards: Some(BTreeSet::from([*card])),
                gpu_mode: None,
            },
        );
        placements.push(placement);
    }
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: active.map(|index| placements[index]),
                generation,
                pid: Some(u32::try_from(replica.0).expect("a small pid").saturating_add(1000)),
                draining: None,
                drain_deadline: None,
            },
            ram_need: flowtilla_router::core::types::Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    registered_model(core, name, model, vec![replica], placements.clone());
    if let Some(active) = active {
        core.models.get_mut(&model).expect("the model").active = Some(placements[active]);
    }
    core.residents.push(model);
    if let Some(choice) = choice {
        core.choice.insert(model, placements[choice]);
    }
    (model, placements)
}

/// A non-resident model, one placement per card in `cards`, with `active`
/// and a recorded pick set by hand (if any).
fn placed_with(
    driver: &mut Driver,
    name: &str,
    cards: &[Card],
    active: Option<usize>,
    choice: Option<usize>,
) -> (ModelId, Vec<PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    let mut placements = Vec::new();
    for card in cards {
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            Placement {
                group: 0,
                cards: Some(BTreeSet::from([*card])),
                gpu_mode: None,
            },
        );
        placements.push(placement);
    }
    registered_model(core, name, model, vec![replica], placements.clone());
    if let Some(active) = active {
        core.models.get_mut(&model).expect("the model").active = Some(placements[active]);
    }
    if let Some(choice) = choice {
        core.choice.insert(model, placements[choice]);
    }
    (model, placements)
}

/// A model with no placements, on one card: its cards are its replica's.
fn plain_on(driver: &mut Driver, name: &str, card: Card) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, cards(&[card]));
    registered_model(core, name, model, vec![replica], Vec::new())
}

/// A card reserved for work outside the router, booked (rule R2.1): so a
/// placement on `card` is held (rule R1.1).
fn booked_hold(driver: &mut Driver, card: Card) -> HoldId {
    let now = driver.now();
    let core = driver.core_mut();
    let model = core.next_model();
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::HoldTurn,
            holds: true,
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
    if core.next_deadline.is_none() {
        core.next_deadline = Some(now + WORKER_BACKOFF_S);
    }
    let hold = core.next_hold();
    core.holds.insert(
        hold,
        Hold {
            model,
            holder: "outside".to_string(),
            pid: None,
            cards: BTreeSet::from([card]),
            state: HoldState::Booked,
            reason: None,
            turn,
            drain: None,
            until: None,
        },
    );
    hold
}

/// The second placement of each resident is the unheld escape that makes a
/// re-pick read the other resident: without it the held placement alone
/// short-circuits the pick and nothing recurses.
#[test]
fn held_residents_with_stale_picks_do_not_recurse_through_cards_of() {
    let mut driver = Driver::new(Config::default());
    let (model_a, placements_a) = resident_with(&mut driver, "A", &[0, 1], Some(0), Some(1));
    let (model_b, _placements_b) = resident_with(&mut driver, "B", &[0, 1], Some(0), Some(1));
    let (model_c, placements_c) = placed_with(&mut driver, "C", &[0], None, None);
    booked_hold(&mut driver, 0);

    assert!(
        choice::conflicts(driver.core(), model_a, model_b),
        "both residents stand on card 0"
    );
    assert_eq!(
        choice::pick(driver.core(), model_c, &[]),
        Some((placements_c[0], Reason::LeastLoad)),
        "C's only placement is held, so its pick answers least load"
    );
    assert_eq!(
        choice::placement_of(driver.core(), model_a, &[]),
        Some((placements_a[1], Some(Reason::Free))),
        "placement_of still re-picks A onto the free card 1, without recursing"
    );
}

#[test]
fn resident_with_stale_pick_and_unheld_active_reads_its_active_placement() {
    let mut driver = Driver::new(Config::default());
    let (model_a, placements_a) = resident_with(&mut driver, "A", &[0, 1], Some(0), Some(1));
    let on_zero = plain_on(&mut driver, "D", 0);
    let on_one = plain_on(&mut driver, "E", 1);

    assert!(choice::conflicts(driver.core(), model_a, on_zero), "A stands on card 0");
    assert!(
        !choice::conflicts(driver.core(), model_a, on_one),
        "A is read on its active card 0, not its stale pick on card 1"
    );
    assert_eq!(
        choice::placement_of(driver.core(), model_a, &[]),
        Some((placements_a[0], None)),
        "unheld, placement_of answers its standing placement (R1.7 step 3)"
    );
}

#[test]
fn resident_without_active_still_takes_the_unplaced_path() {
    let mut driver = Driver::new(Config::default());
    let (model_a, _placements_a) = resident_with(&mut driver, "A", &[0, 1], None, Some(1));
    let on_zero = plain_on(&mut driver, "D", 0);
    let on_one = plain_on(&mut driver, "E", 1);

    assert!(
        choice::conflicts(driver.core(), model_a, on_zero),
        "a resident with no active stands on its first placement"
    );
    assert!(
        !choice::conflicts(driver.core(), model_a, on_one),
        "not on its stale pick on card 1"
    );
}

#[test]
fn non_resident_with_active_still_goes_through_placement_of() {
    let mut driver = Driver::new(Config::default());
    let (model_a, placements_a) = placed_with(&mut driver, "A", &[0, 1], Some(0), Some(1));
    let on_zero = plain_on(&mut driver, "D", 0);
    let on_one = plain_on(&mut driver, "E", 1);
    booked_hold(&mut driver, 0);

    assert!(
        !choice::conflicts(driver.core(), model_a, on_zero),
        "a non-resident re-picks off the held card 0 (R1.7 step 2)"
    );
    assert!(
        choice::conflicts(driver.core(), model_a, on_one),
        "its re-pick is card 1"
    );
    assert_eq!(
        choice::placement_of(driver.core(), model_a, &[]),
        Some((placements_a[1], Some(Reason::Free)))
    );
}
