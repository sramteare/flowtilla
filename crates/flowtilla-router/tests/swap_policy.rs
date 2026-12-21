//! P6.5 step C: the `fewest-tokens` swap policy, behind its switch.
//!
//! Two cards; residents A on card 0 and B on card 1, both co-resident; head
//! C with placements card 0 and card 1 in ONE group, nothing free. A is
//! given many cached conversation tokens and B few through real
//! `RequestEnded` summaries, while both are idle, so the ported rule (equal
//! load, first placement wins) and the fewest-tokens rule disagree: ported
//! ends A, fewest-tokens ends B.
//!
//! Helpers are copied from `tests/card_choice.rs` (two-card setups) and
//! `tests/conv_book.rs` (`RequestEnded` summaries with slots).

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::many_single_char_names,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_router::choice::{self, Reason};
use flowtilla_router::core::state::{Config, Placement};
use flowtilla_router::core::types::{Card, Effect, Event, ModelId, OpId, OpKind, OpResult, TurnId, TurnState};
use flowtilla_router::driver::Driver;
use flowtilla_router::records::RequestSummary;

mod common;

use common::{cold_replica, registered_model};

/// A driver with the given P6.5 switch and fairness bound, co-resident.
fn driver(fewest_tokens: bool, fairness: u32) -> Driver {
    Driver::new(Config {
        co_resident: true,
        swap_fewest_tokens: fewest_tokens,
        swap_fairness: fairness,
        ..Config::default()
    })
}

/// A model with one engine on `cards` and no placements.
fn model_on(driver: &mut Driver, name: &str, cards: Option<BTreeSet<Card>>) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, cards);
    registered_model(core, name, model, vec![replica], Vec::new())
}

/// C: one placement on card 0 and one on card 1, both in group 0.
fn placed_c(driver: &mut Driver) -> (ModelId, Vec<flowtilla_router::core::types::PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    let mut placements = Vec::new();
    for card in [0_u32, 1] {
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            Placement {
                group: 0,
                cards: Some(BTreeSet::from([card])),
                gpu_mode: None,
            },
        );
        placements.push(placement);
    }
    registered_model(core, "C", model, vec![replica], placements.clone());
    (model, placements)
}

/// The op the core has started and not answered yet, in started order.
fn started_op(driver: &Driver) -> Option<(OpId, OpKind)> {
    let core = driver.core();
    driver
        .effects()
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { op, kind, .. } => Some((*op, *kind)),
            Effect::Reply(_)
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .find(|(op, _)| core.ops.contains_key(op))
}

/// Answer every started op, in started order (an old's ending, then the load).
fn answer_open(driver: &mut Driver) {
    loop {
        let Some((op, kind)) = started_op(driver) else { return };
        let result = match kind {
            OpKind::Unload => Ok(OpResult::Done),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
                panic!("the pass opened {kind:?}, which this test does not answer")
            }
        };
        driver.complete_op(op, result);
    }
}

/// One request end to end: join, then answer the swap/load it opened.
fn chat(driver: &mut Driver, model: ModelId) -> TurnId {
    let turn = driver.join(model);
    answer_open(driver);
    turn
}

/// End a running turn with a summary carrying `slot`, `prompt` and `output`.
fn end_with_summary(driver: &mut Driver, turn: TurnId, slot: u32, prompt: u32, output: u32) {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => {
            panic!("turn {turn:?} is not running")
        }
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(RequestSummary {
            slot: Some(slot),
            prompt_tokens: prompt,
            output_tokens: output,
            ..RequestSummary::default()
        })),
    });
}

/// A and B resident, idle, with A holding 1000 cached tokens and B 10, and
/// C placed over both cards in one group.
fn residents_with_tokens(
    fewest_tokens: bool,
    fairness: u32,
) -> (
    Driver,
    ModelId,
    ModelId,
    ModelId,
    Vec<flowtilla_router::core::types::PlacementId>,
) {
    let mut driver = driver(fewest_tokens, fairness);
    let a = model_on(&mut driver, "A", Some(BTreeSet::from([0])));
    let b = model_on(&mut driver, "B", Some(BTreeSet::from([1])));
    let (c, c_placements) = placed_c(&mut driver);
    let first = chat(&mut driver, a);
    end_with_summary(&mut driver, first, 1, 1000, 0);
    let second = chat(&mut driver, b);
    end_with_summary(&mut driver, second, 1, 10, 0);
    assert_eq!(driver.core().residents, vec![a, b], "B loaded beside A");
    assert_eq!(driver.core().cached_tokens(a), 1000, "A holds many cached tokens");
    assert_eq!(driver.core().cached_tokens(b), 10, "B holds few cached tokens");
    (driver, a, b, c, c_placements)
}

/// The swap's olds, as opened.
fn swap_olds(driver: &Driver) -> Vec<ModelId> {
    driver.core().swap.as_ref().expect("the swap to C opened").olds.clone()
}

/// A model with one engine and one placement on `card`, in group 0.
fn placed_on(driver: &mut Driver, name: &str, card: u32) -> (ModelId, flowtilla_router::core::types::PlacementId) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([card])),
            gpu_mode: None,
        },
    );
    registered_model(core, name, model, vec![replica], vec![placement]);
    (model, placement)
}

/// The placement `model` stands on.
fn active(driver: &Driver, model: ModelId) -> Option<flowtilla_router::core::types::PlacementId> {
    driver.core().models.get(&model).and_then(|entry| entry.active)
}

/// Case 1: switch off - the ported rule picks (card 0, ending A), and
/// `victim_streak` stays empty.
#[test]
fn switch_off_picks_the_ported_placement_and_keeps_no_streak() {
    let (mut driver, a, _b, c, c_placements) = residents_with_tokens(false, 3);
    driver.join(c);
    assert_eq!(swap_olds(&driver), vec![a], "the ported rule ends A (first placement)");
    assert_eq!(active(&driver, c), Some(c_placements[0]), "C goes to A's card");
    assert!(driver.core().victim_streak.is_empty(), "ported writes no streaks");
    driver.assert_invariants();
}

/// Case 2: switch on - C goes to B's card (B is ended), even where the
/// ported rule would have chosen A's card. Both policies are asserted.
#[test]
fn switch_on_ends_the_fewest_tokens_resident() {
    // The ported rule on the same setup ends A.
    let (mut off, a, _b, c, c_placements) = residents_with_tokens(false, 3);
    off.join(c);
    assert_eq!(swap_olds(&off), vec![a]);
    assert_eq!(active(&off, c), Some(c_placements[0]));
    // The fewest-tokens rule ends B instead.
    let (mut on, a, b, c, c_placements) = residents_with_tokens(true, 3);
    on.join(c);
    assert_eq!(swap_olds(&on), vec![b], "B loses only 10 cached tokens, A 1000");
    assert_eq!(active(&on, c), Some(c_placements[1]), "C goes to B's card");
    assert_eq!(
        on.core().victim_streak.get(&b),
        Some(&1_u32),
        "B's streak grew on the opened swap"
    );
    assert!(
        !on.core().victim_streak.contains_key(&a),
        "the non-old resident's entry is dropped"
    );
    on.assert_invariants();
}

/// Case 3: fairness. `victim_streak` is set directly (driving two swaps
/// that end B in a row through reloads would need B to come back each time;
/// the streak book is what the choice reads, and the swap opening below
/// drives the book itself). With `swap_fairness: 2`, B at streak 1 is not
/// barred and is ended again; B at streak 2 is barred, so the next choice
/// ends A, and B's entry is gone once that swap opened while B was resident.
#[test]
fn fairness_bars_a_model_at_the_streak_bound() {
    // streak 1 < fairness 2: not barred, B (few tokens) is ended.
    let (mut driver, _a, b, c, c_placements) = residents_with_tokens(true, 2);
    driver.core_mut().victim_streak.insert(b, 1);
    driver.join(c);
    assert_eq!(swap_olds(&driver), vec![b], "streak fairness - 1 is not barred");
    assert_eq!(active(&driver, c), Some(c_placements[1]));
    assert_eq!(
        driver.core().victim_streak.get(&b),
        Some(&2_u32),
        "the opened swap grew B to the bound"
    );
    driver.assert_invariants();

    // streak 2 == fairness 2: barred, so A is ended despite its many tokens.
    let (mut driver, a, b, c, c_placements) = residents_with_tokens(true, 2);
    driver.core_mut().victim_streak.insert(b, 2);
    driver.join(c);
    assert_eq!(swap_olds(&driver), vec![a], "B is protected at the bound");
    assert_eq!(active(&driver, c), Some(c_placements[0]), "the next choice ends A");
    assert!(
        !driver.core().victim_streak.contains_key(&b),
        "B was resident and not an old, so the opened swap dropped its entry"
    );
    assert_eq!(
        driver.core().victim_streak.get(&a),
        Some(&1_u32),
        "A's streak grew on the opened swap"
    );
    driver.assert_invariants();
}

/// Case 4: a free placement wins whatever the tokens.
#[test]
fn free_placement_wins_whatever_the_tokens() {
    let mut driver = driver(true, 3);
    let a = model_on(&mut driver, "A", Some(BTreeSet::from([0])));
    let (c, c_placements) = placed_c(&mut driver);
    let first = chat(&mut driver, a);
    end_with_summary(&mut driver, first, 1, 1000, 0);
    assert_eq!(driver.core().cached_tokens(a), 1000);
    let mark = driver.mark();
    driver.join(c);
    assert_eq!(
        active(&driver, c),
        Some(c_placements[1]),
        "card 1 is free: step 1 wins over A's 1000 cached tokens"
    );
    assert!(
        !driver
            .effects_since(mark)
            .iter()
            .any(|effect| matches!(effect, Effect::StartOp { kind, .. } if *kind == OpKind::Unload)),
        "no old ends for a free placement"
    );
    answer_open(&mut driver);
    assert_eq!(driver.core().residents, vec![a, c], "C loaded beside A");
    driver.assert_invariants();
}

/// Case 5: every candidate barred -> the ported choice. A is busier in
/// tokens (1000 vs 10) but less loaded (1 vs 3 running), so fewest-tokens
/// would end B and the ported rule ends A; with both streaks at the bound
/// the choice falls back to ported and ends A.
#[test]
fn every_candidate_barred_uses_the_ported_choice() {
    let (mut driver, a, b, c, c_placements) = residents_with_tokens(true, 2);
    driver.core_mut().victim_streak.insert(a, 2);
    driver.core_mut().victim_streak.insert(b, 2);
    // Real running turns, so the load counts are the rules' own: A 1, B 3.
    driver.join(a);
    driver.join(b);
    driver.join(b);
    driver.join(b);
    let (placement, reason) = choice::pick(driver.core(), c, &[]).expect("C has placements");
    assert_eq!(
        placement, c_placements[0],
        "both barred: ported picks the less loaded (A)"
    );
    assert_eq!(reason, Reason::LeastLoad);
    driver.assert_invariants();
}

/// Pins: the streak bound is reached through real swaps, not a seeded
/// book - B is ended by two busy swaps in a row (reloaded through a real
/// turn each time), `victim_streak[B]` reaches `swap_fairness: 2`, and
/// the third busy choice ends A instead.
#[test]
fn streaks_reach_the_bound_through_real_swaps() {
    let (mut driver, a, b, c, c_placements) = residents_with_tokens(true, 2);
    // First busy swap: B (few tokens) is ended.
    let turn = chat(&mut driver, c);
    assert_eq!(driver.core().residents, vec![a, c], "first swap ended B");
    assert_eq!(active(&driver, c), Some(c_placements[1]));
    assert_eq!(driver.core().victim_streak.get(&b), Some(&1_u32));
    end_with_summary(&mut driver, turn, 1, 0, 0);
    // Reload B through a real turn: it ends C, and B's streak survives
    // while B was not resident.
    let turn = chat(&mut driver, b);
    assert_eq!(driver.core().residents, vec![a, b], "B reloaded beside A");
    assert_eq!(driver.core().victim_streak.get(&b), Some(&1_u32));
    end_with_summary(&mut driver, turn, 1, 10, 0);
    assert_eq!(driver.core().cached_tokens(b), 10, "B re-booked few tokens");
    // Second busy swap: B is ended again, reaching the bound.
    let turn = chat(&mut driver, c);
    assert_eq!(driver.core().residents, vec![a, c], "second swap ended B");
    assert_eq!(driver.core().victim_streak.get(&b), Some(&2_u32), "B at the bound");
    end_with_summary(&mut driver, turn, 1, 0, 0);
    let turn = chat(&mut driver, b);
    assert_eq!(driver.core().residents, vec![a, b], "B reloaded again");
    end_with_summary(&mut driver, turn, 1, 10, 0);
    // Third busy choice: B is barred, so A is ended instead.
    driver.join(c);
    assert_eq!(swap_olds(&driver), vec![a], "third choice ends A, not barred B");
    assert_eq!(active(&driver, c), Some(c_placements[0]));
    driver.assert_invariants();
}

/// Pins: a swap with no olds (a model loading on a free card beside the
/// residents) is not a victim choice and leaves `victim_streak` unchanged.
#[test]
fn a_swap_with_no_olds_leaves_victim_streak_unchanged() {
    let (mut driver, a, b, c, _c_placements) = residents_with_tokens(true, 3);
    // Earn B a streak through a real swap, then reload B so B is resident
    // again with its entry standing.
    let turn = chat(&mut driver, c);
    assert_eq!(driver.core().victim_streak.get(&b), Some(&1_u32));
    end_with_summary(&mut driver, turn, 1, 0, 0);
    let turn = chat(&mut driver, b);
    assert_eq!(driver.core().residents, vec![a, b]);
    end_with_summary(&mut driver, turn, 1, 10, 0);
    assert_eq!(driver.core().victim_streak.get(&b), Some(&1_u32));
    // D loads on free card 2 beside A and B: no olds end.
    let (d, d_placement) = placed_on(&mut driver, "D", 2);
    driver.join(d);
    assert_eq!(swap_olds(&driver), Vec::<ModelId>::new(), "free card ends nobody");
    assert_eq!(active(&driver, d), Some(d_placement));
    assert_eq!(
        driver.core().victim_streak.get(&b),
        Some(&1_u32),
        "the free load did not un-bar B"
    );
    answer_open(&mut driver);
    assert_eq!(driver.core().residents, vec![a, b, d], "D loaded beside the residents");
    assert_eq!(driver.core().victim_streak.get(&b), Some(&1_u32));
    driver.assert_invariants();
}

/// Pins: with co-resident off there is no victim choice (the old is always
/// `current`), so swaps write no streak even with the switch on.
#[test]
fn co_resident_off_swaps_write_no_streak() {
    let mut driver = Driver::new(Config {
        co_resident: false,
        swap_fewest_tokens: true,
        swap_fairness: 2,
        ..Config::default()
    });
    let a = model_on(&mut driver, "A", Some(BTreeSet::from([0])));
    let b = model_on(&mut driver, "B", Some(BTreeSet::from([1])));
    let turn = chat(&mut driver, a);
    end_with_summary(&mut driver, turn, 1, 10, 0);
    let turn = chat(&mut driver, b);
    end_with_summary(&mut driver, turn, 1, 10, 0);
    assert_eq!(driver.core().residents, vec![b], "the swap ended A");
    assert!(
        driver.core().victim_streak.is_empty(),
        "co-resident off writes no streaks"
    );
    let _turn = chat(&mut driver, a);
    assert_eq!(driver.core().residents, vec![a], "the swap ended B");
    assert!(
        driver.core().victim_streak.is_empty(),
        "co-resident off still writes no streaks"
    );
    driver.assert_invariants();
}

/// Pins: a swap that ends A while B stays resident removes B's entry -
/// B survived a victim choice, so its streak no longer counts.
#[test]
fn a_swap_ending_a_while_b_stays_resident_removes_bs_entry() {
    let (mut driver, a, b, c, c_placements) = residents_with_tokens(true, 2);
    // B at the bound is barred, so the choice ends A and B survives.
    driver.core_mut().victim_streak.insert(b, 2);
    driver.join(c);
    assert_eq!(swap_olds(&driver), vec![a], "A is ended, B stays resident");
    assert_eq!(active(&driver, c), Some(c_placements[0]));
    assert!(
        !driver.core().victim_streak.contains_key(&b),
        "B survived a victim choice: its entry is removed"
    );
    assert_eq!(driver.core().victim_streak.get(&a), Some(&1_u32));
    driver.assert_invariants();
}
