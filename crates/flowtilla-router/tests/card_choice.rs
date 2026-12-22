//! The card choice at the Core level (`docs/plan.md` §6, task 7a): which card a
//! model loads on, ported from `serve/tests/test_router.py` class `CardChoice`.
//!
//! The Python drives a whole router over HTTP with threads and a fake
//! `free_mib`. Here a model's placements and the machine's free VRAM go in
//! through the driver - placements as `Core` records, the reading as an
//! `Event::Hw` - and `choice::pick`, `choice::placement_of` and `choice::place`
//! are called where the Python calls `_pick`, `_placement_of` and `_place`.
//! `schedule` does not call them yet (5a-5e are not landed), so the request,
//! the load and the unload are the test's own helpers, in the Python's order.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;
use std::time::Instant;

use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::bounds::{QUEUE_DEADLINE, WORKER_BACKOFF_S};
use flowtilla_router::choice::{self, Reason};
use flowtilla_router::core::state::{Config, Core, Placement};
use flowtilla_router::core::types::{
    Effect, Event, Hold, HoldId, HoldState, ModelId, PlacementId, ReplicaId, ReplicaState, Turn, TurnId, TurnKind,
    TurnState,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model};

/// A GiB in MiB, as the Python's `10 * 1024` free MiB figures read.
const GIB: u64 = 1024;

/// What a card the test says nothing about has free (Python: `CardChoice.FREE_MIB`).
const FREE_MIB: u64 = 40 * GIB;

/// The cards a total reading says a card holds, which no rule reads (R1.3 reads
/// the free MiB only).
const TOTAL_MIB: u64 = 80 * GIB;

/// The six models of `CardChoice.make_router`, and the placements of the placed
/// ones in the order they were written.
struct Table {
    /// `A`: `gpu_indices = [0]`, no placements.
    a: ModelId,
    /// `B`: `gpu_indices = [1]`, no placements.
    b: ModelId,
    /// `C`: `"gpu": "any"` over the two cards, both in group 0.
    c: ModelId,
    /// `D`: written out, each placement its own group.
    d: ModelId,
    /// `E`: `"all"` split, then `"any"`.
    e: ModelId,
    /// `F`: one placement, one group.
    f: ModelId,
    /// C's placements.
    c_placements: Vec<PlacementId>,
    /// D's placements.
    d_placements: Vec<PlacementId>,
    /// E's placements.
    e_placements: Vec<PlacementId>,
    /// F's placements.
    f_placements: Vec<PlacementId>,
}

/// A router with the six models of `CardChoice.make_router` and nothing else:
/// no residents, no turns and no reading yet.
///
/// The models keep the Python's letters (A to F), which is what its tests name.
#[allow(clippy::many_single_char_names)]
fn table() -> (Driver, Table) {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let a = plain(&mut driver, "A", 0);
    let b = plain(&mut driver, "B", 1);
    let (c, c_placements) = placed(&mut driver, "C", &[&[0], &[1]], Some(&[0, 0]));
    let (d, d_placements) = placed(&mut driver, "D", &[&[0, 1], &[1]], None);
    let (e, e_placements) = placed(&mut driver, "E", &[&[0, 1], &[0], &[1]], Some(&[0, 1, 1]));
    let (f, f_placements) = placed(&mut driver, "F", &[&[0]], None);
    (
        driver,
        Table {
            a,
            b,
            c,
            d,
            e,
            f,
            c_placements,
            d_placements,
            e_placements,
            f_placements,
        },
    )
}

/// A model with no placements on one card: the Python's
/// `self.svcs["A"].gpu_indices = [0]`.
fn plain(driver: &mut Driver, name: &str, card: u32) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, Some(BTreeSet::from([card])));
    registered_model(core, name, model, vec![replica], Vec::new())
}

/// A model wired the way `Base.placed` wires it: one placement per card set, in
/// the groups given, each its own when `groups` is None.
fn placed(driver: &mut Driver, name: &str, cards: &[&[u32]], groups: Option<&[usize]>) -> (ModelId, Vec<PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    let mut placements = Vec::new();
    for (index, cards) in cards.iter().enumerate() {
        let placement = core.next_placement();
        let group = groups.map_or(index, |groups| groups[index]);
        core.placements.insert(
            placement,
            Placement {
                group,
                cards: Some(cards.iter().copied().collect()),
                gpu_mode: None,
            },
        );
        placements.push(placement);
    }
    registered_model(core, name, model, vec![replica], placements);
    (model, placements_for(driver.core(), model))
}

/// The model's placements, in the order it was written.
fn placements_for(core: &Core, model: ModelId) -> Vec<PlacementId> {
    core.models
        .get(&model)
        .map_or(Vec::new(), |entry| entry.placements.clone())
}

/// One reading of the machine (rule R1.3): the cards listed, at `free` MiB each,
/// sent as the `Hw` event the sampler sends. The Python replaces
/// `router.free_mib` with a fake; a card it does not list has no reading, which
/// the rules read as the most free (R1.11).
fn sample(driver: &mut Driver, free: &[(u32, u64)]) {
    let snapshot = Snapshot {
        taken_at: driver.now(),
        cards: free
            .iter()
            .map(|(card, mib)| CardReading {
                nvml_index: *card,
                cuda_index: Some(*card),
                total_mib: Some(TOTAL_MIB),
                free_mib: Some(*mib),
                processes: Some(Vec::new()),
            })
            .collect(),
        available_ram_mib: Some(64 * 1024),
    };
    driver.step(Event::Hw(snapshot));
}

/// Every card at `FREE_MIB`, as `CardChoice.setUp` leaves the fake reader.
fn sample_every_card(driver: &mut Driver) {
    sample(driver, &[(0, FREE_MIB), (1, FREE_MIB)]);
}

/// The model has loaded: placed on the placement the router picked (when it has
/// placements), its engine Resident and `running` requests granted on it, the
/// choice spent and the round-robin moved past it (rules R1.8, R1.9, R1.6). The
/// Python's `chat`, whose answer is the reply the handler sends.
fn loaded(driver: &mut Driver, model: ModelId, running: u64) {
    if !placements_for(driver.core(), model).is_empty() {
        choice::place(driver.core_mut(), model, &[]);
    }
    let active = driver.core().models[&model].active;
    // `Service.use` gives the engine the placement's cards; a model with no
    // placements keeps the cards it was written with.
    let on_cards = active.map(|placement| {
        driver
            .core()
            .placements
            .get(&placement)
            .and_then(|placement| placement.cards.clone())
    });
    let replica = engine_of(driver.core_mut(), model);
    let generation = driver.core_mut().next_generation();
    {
        let core = driver.core_mut();
        core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
            placement: active,
            generation,
            pid: Some(pid_of(replica)),
            draining: None,
            drain_deadline: None,
        };
        if let Some(cards) = on_cards {
            core.replicas.get_mut(&replica).expect("the replica").cards = cards;
        }
        core.models.get_mut(&model).expect("the model").replicas.push(replica);
        core.residents.push(model);
        core.current = Some(model);
        core.running_by.insert(model, running);
        for _ in 0..running {
            let turn = core.next_turn();
            core.turns.insert(
                turn,
                Turn {
                    model,
                    kind: TurnKind::Request,
                    holds: true,
                    own_generation: false,
                    state: TurnState::Running { replica, generation },
                    error: None,
                    session: None,
                    prefix: String::new(),
                    live: None,
                },
            );
            core.running += 1;
        }
    }
    choice::end_choice(driver.core_mut(), model);
    choice::round_up(driver.core_mut(), model);
}

/// The model's engine: the replica it has and nothing is running on, or a fresh
/// one. A reload reuses it, as `Service.load` reuses the engine.
fn engine_of(core: &mut Core, model: ModelId) -> ReplicaId {
    let cold = core.replicas.iter().find_map(|(id, replica)| {
        (replica.model == model && matches!(replica.state, ReplicaState::Cold)).then_some(*id)
    });
    cold.unwrap_or_else(|| core.next_replica())
}

/// A process id no other replica claims, so the pid invariant holds.
#[allow(clippy::cast_possible_truncation)] // a test's replica ids are far below 2^32
fn pid_of(replica: ReplicaId) -> u32 {
    4000 + replica.0 as u32
}

/// The model unloaded: its granted turns end, its engine goes, it leaves
/// `residents` and its placement and choice go with it (rule R1.9). The engine
/// end itself is 5a's `schedule::on_unload`.
fn unloaded(driver: &mut Driver, model: ModelId) {
    ended(driver, model, u64::MAX);
    let core = driver.core_mut();
    core.residents.retain(|resident| *resident != model);
    if core.current == Some(model) {
        core.current = None;
    }
    for replica in placements_replicas(core, model) {
        core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Cold;
    }
    if let Some(entry) = core.models.get_mut(&model) {
        entry.active = None;
    }
    choice::end_choice(core, model);
}

/// Every replica of the model.
fn placements_replicas(core: &Core, model: ModelId) -> Vec<ReplicaId> {
    core.models
        .get(&model)
        .map_or(Vec::new(), |entry| entry.replicas.clone())
}

/// `count` of the model's granted turns end (the Python's
/// `router.running_by[svc] = n`): they leave the table and the counters.
fn ended(driver: &mut Driver, model: ModelId, count: u64) {
    let core = driver.core_mut();
    let mut ended = 0_u64;
    core.turns.retain(|_turn, entry| {
        if ended < count && entry.model == model && matches!(entry.state, TurnState::Running { .. }) {
            ended += 1;
            false
        } else {
            true
        }
    });
    core.running = core.running.saturating_sub(ended);
    if let Some(counted) = core.running_by.get_mut(&model) {
        *counted = counted.saturating_sub(ended);
        if *counted == 0 {
            core.running_by.remove(&model);
        }
    }
}

/// The placement the model's engine stands on.
fn active(driver: &Driver, model: ModelId) -> Option<PlacementId> {
    driver.core().models.get(&model).and_then(|entry| entry.active)
}

/// The cards of a placement, sorted as the log line and the Python's
/// `sorted(...)` print them.
fn cards(core: &Core, placement: PlacementId) -> Vec<u32> {
    core.placements
        .get(&placement)
        .and_then(|placement| placement.cards.clone())
        .map_or(Vec::new(), |cards| cards.into_iter().collect())
}

/// The cards the model's active placement stands on.
fn active_cards(driver: &Driver, model: ModelId) -> Vec<u32> {
    active(driver, model).map_or(Vec::new(), |placement| cards(driver.core(), placement))
}

/// Python: tests/test_router.py::CardChoice::test_any_alternates_the_two_cards_it_loads_on
///
/// Rule R1.6: the pointer moves past the placement the model loaded on, so its
/// next load takes the next one. `schedule` does not call `round_up` yet (5b
/// owns the load's success), so `loaded` does, as `Router.load` does.
#[test]
fn any_alternates_the_two_cards_it_loads_on() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    for card in [0_usize, 1, 0] {
        loaded(&mut driver, table.c, 0);
        assert_eq!(
            active(&driver, table.c),
            Some(table.c_placements[card]),
            "the load on card {card}"
        );
        unloaded(&mut driver, table.c);
    }
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_a_card_a_model_holds_is_left_alone_whatever_the_pointer_says
///
/// Rule R1.4: a placement whose cards clash with a resident is not free, whatever
/// the round-robin points at. A is resident on card 0 and the pointer is at 0.
#[test]
fn a_card_a_model_holds_is_left_alone_whatever_the_pointer_says() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.c, 0);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_card_with_more_free_vram_comes_first
///
/// Rule R1.3 and R1.4: of the free cards the most free comes first, in 8192 MiB
/// steps - card 1 has 90 GiB against card 0's 10.
#[test]
fn the_card_with_more_free_vram_comes_first() {
    let (mut driver, table) = table();
    sample(&mut driver, &[(0, 10 * GIB), (1, 90 * GIB)]);
    loaded(&mut driver, table.c, 0);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_card_with_more_free_vram_comes_first_the_other_way_round
#[test]
fn the_card_with_more_free_vram_comes_first_the_other_way_round() {
    let (mut driver, table) = table();
    sample(&mut driver, &[(0, 90 * GIB), (1, 10 * GIB)]);
    loaded(&mut driver, table.c, 0);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[0]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_with_nothing_free_it_takes_the_least_loaded_resident_s_card
///
/// Rule R1.5 step 2: with no free card the least loaded resident's card wins -
/// B's one turn against A's three - and `pick` is called directly, as the Python
/// calls `router._pick(c, [])`.
#[test]
fn with_nothing_free_it_takes_the_least_loaded_resident_s_card() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 3);
    loaded(&mut driver, table.b, 1);
    let (placement, _reason) = choice::pick(driver.core(), table.c, &[]).expect("C has placements");
    assert_eq!(placement, table.c_placements[1]);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_least_loaded_of_every_group_wins_over_the_first_groups_dearer_one
///
/// Rule R1.5 step 2: a group's order is a preference, not a wall. With A idle on
/// card 0 and B carrying two turns on card 1, E's card-0 placement is the least
/// loaded of every placement of every group, so A is the only old and B is never
/// drained (the olds themselves are the swap's, rule S5, task 5b).
#[test]
fn the_least_loaded_of_every_group_wins_over_the_first_groups_dearer_one() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.b, 2);
    let (placement, reason) = choice::pick(driver.core(), table.e, &[]).expect("E has placements");
    assert_eq!(placement, table.e_placements[1]);
    assert_eq!(reason, Reason::LeastLoad);
    queued(&mut driver, table.e);
    let effects = choice::place(driver.core_mut(), table.e, &[]);
    assert_eq!(
        lines(&effects),
        ["[server] E on cards [0] (placement 2 of 3, least load)"]
    );
    choice::end_choice(driver.core_mut(), table.e);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_lesser_of_two_busy_cards_wins_over_the_split
///
/// Rule R1.5 step 2: card 1 is B's, and B's one turn is less than A's three, so
/// the single card on card 1 beats the split over both (the old it drains, `[b]`,
/// is the swap's, rule S5, task 5b).
#[test]
fn the_lesser_of_two_busy_cards_wins_over_the_split() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 3);
    loaded(&mut driver, table.b, 1);
    let (placement, _reason) = choice::pick(driver.core(), table.e, &[]).expect("E has placements");
    assert_eq!(placement, table.e_placements[2]);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_split_group_wins_a_tie_between_two_busy_cards
///
/// Rule R1.5 step 2 and R1.7: card 1 has ten times the free VRAM of card 0, and a
/// ranking that put the free VRAM ahead of the group order would take card 1
/// alone. With both residents idle every placement is equally loaded, so the
/// group's order breaks the tie: the split over both cards.
#[test]
fn the_split_group_wins_a_tie_between_two_busy_cards() {
    let (mut driver, table) = table();
    sample(&mut driver, &[(0, 10 * GIB), (1, 90 * GIB)]);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.b, 0);
    let (placement, _reason) = choice::pick(driver.core(), table.e, &[]).expect("E has placements");
    assert_eq!(placement, table.e_placements[0]);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_split_comes_first_and_a_single_card_when_one_is_held
///
/// Rule R1.5 step 1: with nothing resident the split over both cards comes first,
/// and once B holds card 1 the single card on card 0 comes first, beside it.
#[test]
fn the_split_comes_first_and_a_single_card_when_one_is_held() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.e, 0);
    assert_eq!(active(&driver, table.e), Some(table.e_placements[0]));
    unloaded(&mut driver, table.e);
    loaded(&mut driver, table.b, 0);
    loaded(&mut driver, table.e, 0);
    assert_eq!(active(&driver, table.e), Some(table.e_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_a_model_with_explicit_placements_still_takes_the_first_free_one
///
/// Rule R1.5 step 1: a model the config wrote out has one group per placement, and
/// the group's order decides over the free VRAM - until a resident holds the first
/// group's card, and then the first free one wins.
#[test]
fn a_model_with_explicit_placements_still_takes_the_first_free_one() {
    let (mut driver, table) = table();
    sample(&mut driver, &[(0, 10 * GIB), (1, 90 * GIB)]);
    loaded(&mut driver, table.d, 0);
    assert_eq!(active(&driver, table.d), Some(table.d_placements[0]));
    unloaded(&mut driver, table.d);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.d, 0);
    assert_eq!(active(&driver, table.d), Some(table.d_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_line_says_free_when_a_card_was_free
///
/// Rule R1.8: the line names the reason, and a card that was free for it says
/// `free`. The Python captures stdout; the core logs an `Effect::Log`.
#[test]
fn the_line_says_free_when_a_card_was_free() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    queued(&mut driver, table.c);
    let effects = choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(lines(&effects), ["[server] C on cards [0] (placement 1 of 2, free)"]);
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_line_says_least_load_when_no_card_is_free
#[test]
fn the_line_says_least_load_when_no_card_is_free() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 3);
    loaded(&mut driver, table.b, 1);
    queued(&mut driver, table.c);
    let effects = choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(
        lines(&effects),
        ["[server] C on cards [1] (placement 2 of 2, least load)"]
    );
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_line_says_only_when_there_is_one_placement
#[test]
fn the_line_says_only_when_there_is_one_placement() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    queued(&mut driver, table.f);
    let effects = choice::place(driver.core_mut(), table.f, &[]);
    assert_eq!(lines(&effects), ["[server] F on cards [0] (placement 1 of 1, only)"]);
    assert_eq!(active(&driver, table.f), Some(table.f_placements[0]));
    choice::end_choice(driver.core_mut(), table.f);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_a_card_s_free_vram_is_read_once_for_two_seconds
///
/// adapted: the core reads no hardware, so there is no reader to count; the
/// reading is the last `Hw` snapshot and `flowtilla_hw::CachedReader` is what keeps
/// it for `FREE_CACHE_S`. The twin: one snapshot is one reading per card, and the
/// second load uses it without any new reading.
#[test]
fn a_card_s_free_vram_is_read_once_for_two_seconds() {
    let (mut driver, table) = table();
    sample(&mut driver, &[(0, 10 * GIB), (1, 90 * GIB)]);
    for _ in 0..2 {
        loaded(&mut driver, table.c, 0);
        assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
        unloaded(&mut driver, table.c);
    }
    assert_eq!(
        driver.core().free.len(),
        2,
        "one reading per card, from the one snapshot"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_choice_holds_while_the_model_loads
///
/// Rule R1.7 step 4 and R1.9: the choice holds while the model loads, so the cards
/// `_cards` reads cannot disagree with the placement the engine stands on. `_cards`
/// is rule S6 (task 8b), so the twin reads the placement it would read.
#[test]
fn the_choice_holds_while_the_model_loads() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.b, 0);
    queued(&mut driver, table.c);
    choice::place(driver.core_mut(), table.c, &[]);
    let (placement, _reason) = choice::placement_of(driver.core(), table.c, &[]).expect("C has placements");
    assert_eq!(Some(placement), active(&driver, table.c));
    assert_eq!(driver.core().choice.get(&table.c), Some(&table.c_placements[0]));
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_model_loads_on_the_card_it_said_and_drains_that_one
///
/// Rule R1.8: the model loads on the card the line said. Which old the worker ends
/// for it - the resident on that card - is the swap's (rule S5, task 5b), so the
/// drain is not asserted here.
#[test]
fn the_model_loads_on_the_card_it_said_and_drains_that_one() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.b, 0);
    queued(&mut driver, table.c);
    let effects = choice::place(driver.core_mut(), table.c, &[]);
    let said = lines(&effects);
    assert_eq!(
        said.iter().filter(|line| line.contains("on cards")).count(),
        1,
        "{said:?}"
    );
    let card = active_cards(&driver, table.c);
    assert_eq!(
        said,
        [format!(
            "[server] C on cards [{}] (placement 1 of 2, least load)",
            listed(&card)
        )]
    );
    assert_eq!(driver.core().residents, [table.a, table.b], "nothing drained yet");
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_a_second_wake_does_not_flip_the_placement
///
/// Rule R1.8: the worker's next wake before the load places it again, and the
/// placement is the same, so the router says nothing the second time.
#[test]
fn a_second_wake_does_not_flip_the_placement() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.b, 0);
    queued(&mut driver, table.c);
    let mut said = lines(&choice::place(driver.core_mut(), table.c, &[]));
    said.extend(lines(&choice::place(driver.core_mut(), table.c, &[])));
    assert_eq!(said.len(), 1, "{said:?}");
    let (placement, _reason) = choice::placement_of(driver.core(), table.c, &[]).expect("C has placements");
    assert_eq!(Some(placement), active(&driver, table.c));
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: adapted: `CardChoice::test_a_second_wake_does_not_flip_the_placement`
/// wakes with both cards held, so the second pass answers `(active, None)`; this is
/// the same no-op of rule R1.8 with a card free, where the re-pick names the
/// placement the model already stands on.
#[test]
fn a_wake_on_a_free_card_does_not_say_it_again() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    queued(&mut driver, table.c);
    let mut said = lines(&choice::place(driver.core_mut(), table.c, &[]));
    said.extend(lines(&choice::place(driver.core_mut(), table.c, &[])));
    assert_eq!(said, ["[server] C on cards [0] (placement 1 of 2, free)"]);
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_a_failed_load_lets_the_next_pick_choose_again
///
/// Rule R1.6: a failed load ends the placement it tried and does not move the
/// pointer, so the next pick chooses the same card again. Ending the placement is
/// the load failure's (rule F3, task 5b).
#[test]
fn a_failed_load_lets_the_next_pick_choose_again() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.b, 0);
    queued(&mut driver, table.c);
    let mut said = lines(&choice::place(driver.core_mut(), table.c, &[]));
    driver.core_mut().models.get_mut(&table.c).expect("C").active = None;
    said.extend(lines(&choice::place(driver.core_mut(), table.c, &[])));
    assert_eq!(
        said,
        [
            "[server] C on cards [0] (placement 1 of 2, least load)".to_string(),
            "[server] C on cards [0] (placement 1 of 2, least load)".to_string()
        ]
    );
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_the_choice_holds_when_the_free_vram_turns_under_it
///
/// Rule R1.7 step 4: the pick says card 0 once the values turn round, but it is not
/// free, so the choice holds and the model stays on card 1. The Python drops the
/// 2 s cache to let the next read see the new values; here the second `Hw` event is
/// that read (R1.3).
#[test]
fn the_choice_holds_when_the_free_vram_turns_under_it() {
    let (mut driver, table) = table();
    sample(&mut driver, &[(0, 10 * GIB), (1, 90 * GIB)]);
    loaded(&mut driver, table.a, 0);
    loaded(&mut driver, table.b, 0);
    queued(&mut driver, table.c);
    choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(active_cards(&driver, table.c), [1]);
    sample(&mut driver, &[(0, 90 * GIB), (1, 10 * GIB)]);
    choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(active_cards(&driver, table.c), [1]);
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_a_chosen_card_is_reconsidered_after_the_queued_turn_left
///
/// Rule R1.9 (FIX-12 F): the sticky choice must not outlive a queued turn that
/// left, so the model's next request picks again instead of loading over the
/// resident whose turn is over. `schedule::on_leave` (task 5a) owns the drop and is
/// not landed, so the test does what the rule asks of it.
#[test]
fn a_chosen_card_is_reconsidered_after_the_queued_turn_left() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 1);
    loaded(&mut driver, table.b, 2);
    let turn = queued(&mut driver, table.c);
    choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(active_cards(&driver, table.c), [0]);
    ended(&mut driver, table.a, 1);
    unloaded(&mut driver, table.b);
    left(&mut driver, turn);
    choice::end_choice(driver.core_mut(), table.c);
    assert!(!driver.core().choice.contains_key(&table.c), "the turn left");
    driver.assert_invariants();
    choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(active_cards(&driver, table.c), [1], "the free card, not over A");
    assert!(
        driver.core().residents.contains(&table.a),
        "A stands: it was never drained for C"
    );
    assert!(driver.core().queue.is_empty());
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CardChoice::test_a_pick_made_while_every_card_was_busy_is_reconsidered_when_one_goes_free
///
/// Rule R1.7 step 4 (M1): a pick binds only once the swap for it has started or the
/// model is loading, so until then a free placement beats it - and a still-busy one
/// keeps the pick, so the choice does not flap.
#[test]
fn a_pick_made_while_every_card_was_busy_is_reconsidered_when_one_goes_free() {
    let (mut driver, table) = table();
    sample_every_card(&mut driver);
    loaded(&mut driver, table.a, 1);
    loaded(&mut driver, table.b, 2);
    queued(&mut driver, table.c);
    choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(active_cards(&driver, table.c), [0], "the least loaded of two");
    ended(&mut driver, table.a, 1);
    unloaded(&mut driver, table.b);
    choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(active_cards(&driver, table.c), [1], "the free card instead of A");
    assert!(driver.core().residents.contains(&table.a), "A stands");
    loaded(&mut driver, table.b, 2);
    choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(active_cards(&driver, table.c), [1], "the pick does not flap");
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: adapted: no `CardChoice` test leaves a card unreadable (its fake reader
/// answers every card), so this pins rule R1.3's `_step_of` and R1.11 for a card the
/// machine does not report: it counts as the most free, and so comes first.
#[test]
fn a_card_the_snapshot_does_not_list_is_the_most_free() {
    let (mut driver, table) = table();
    sample(&mut driver, &[(0, 10 * GIB)]);
    loaded(&mut driver, table.c, 0);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: adapted: no `CardChoice` test reserves a card and then picks (the
/// reservation tests are `CardReserve`, task 9a), so this pins the hold half of
/// rule R1.1 and R1.4's `_free_key`: a placement on a reserved card is not a
/// candidate, however free its card is. The outside-process half is 7b's (R1.2).
#[test]
fn a_card_a_hold_stands_for_is_skipped() {
    let (mut driver, table) = table();
    sample(&mut driver, &[(0, 10 * GIB), (1, 90 * GIB)]);
    booked_hold(&mut driver, 1);
    loaded(&mut driver, table.c, 0);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[0]));
    driver.assert_invariants();
}

/// The lines the core logged, in order.
fn lines(effects: &[Effect]) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Log { line } => Some(line.clone()),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::SwapNote(_) => None,
        })
        .collect()
}

/// The core's queued turn for the model, as the worker's head has it: its
/// placement must hold while it loads (the Python's `CardChoice.queued`).
fn queued(driver: &mut Driver, model: ModelId) -> TurnId {
    let now = driver.now();
    queued_turn(driver.core_mut(), model, TurnKind::Request, now)
}

/// A turn's state while it waits for its place (T1): it took its place at `now`
/// and gives up `QUEUE_DEADLINE` after it - the bound the Python does not have,
/// which waits until the client leaves (design.md §8, M6).
fn queued_at(now: Instant) -> TurnState {
    TurnState::Queued {
        at: now,
        deadline: now + QUEUE_DEADLINE,
    }
}

/// A turn of `kind` queued for `model` at `now`, in the table and in the queue,
/// with the core's next deadline armed so the queue has a worker (I7).
fn queued_turn(core: &mut Core, model: ModelId, kind: TurnKind, now: Instant) -> TurnId {
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind,
            holds: false,
            own_generation: false,
            state: queued_at(now),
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
    turn
}

/// A card reserved for work outside the router, booked and waiting for its drain
/// (rule R2.1): the stand-in model, the turn it sits in and the hold itself.
fn booked_hold(driver: &mut Driver, card: u32) -> HoldId {
    let now = driver.now();
    let core = driver.core_mut();
    let model = core.next_model();
    let turn = queued_turn(core, model, TurnKind::HoldTurn, now);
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

/// The cards as the log line and the Python's `sorted(...)` print them.
fn listed(cards: &[u32]) -> String {
    cards.iter().map(u32::to_string).collect::<Vec<_>>().join(", ")
}

/// The turn leaves before its grant (rule T11): it is out of the queue and no
/// longer queued. `schedule::on_leave` (task 5a) owns the real one, and with it the
/// drop of the choice (R1.9).
fn left(driver: &mut Driver, turn: TurnId) {
    let core = driver.core_mut();
    core.queue.retain(|queued| *queued != turn);
    if let Some(entry) = core.turns.get_mut(&turn) {
        entry.state = TurnState::Left;
    }
}

/// The Python's `test_a_queued_model_conflicting_with_two_residents_blocks_their_new_requests`
/// (rules S5, S6): the card clash the swap's olds list is read off.
///
/// Python: tests/test_router.py::CoResident::test_a_queued_model_conflicting_with_two_residents_blocks_their_new_requests
/// adapted: the two residents standing beside each other, the queued model
/// blocking their new requests and the swap that ends both olds are the
/// co-resident admission's (T4) and the swap's olds list's (S5: every non-hold
/// resident that conflicts with the head), which task 5c opens with `admit_co`.
/// What lands here is the reading they share - `choice::conflicts` over S6's
/// cards - so the Python's A on card 0, B on card 1 and C over both cards clash
/// as that test sets them up, A and B do not clash with each other, and unknown
/// cards clash with everything.
#[test]
fn a_model_conflicting_with_two_residents_conflicts_with_both() {
    let mut driver = Driver::new(Config::default());
    let a = plain(&mut driver, "A", 0);
    let b = plain(&mut driver, "B", 1);
    let c = {
        let core = driver.core_mut();
        let model = core.next_model();
        let replica = cold_replica(core, model, Some(BTreeSet::from([0, 1])));
        registered_model(core, "C", model, vec![replica], Vec::new())
    };
    let unknown = {
        let core = driver.core_mut();
        let model = core.next_model();
        let replica = cold_replica(core, model, None);
        registered_model(core, "D", model, vec![replica], Vec::new())
    };

    assert!(choice::conflicts(driver.core(), c, a), "C shares card 0 with A");
    assert!(choice::conflicts(driver.core(), c, b), "C shares card 1 with B");
    assert!(!choice::conflicts(driver.core(), a, b), "A and B hold disjoint cards");
    assert!(
        choice::conflicts(driver.core(), unknown, a),
        "unknown cards conflict with everything (S6)"
    );
    driver.assert_invariants();
}
