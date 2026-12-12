//! TM10b-1 (lane E): the watched-cards union - the one list of cards the
//! hardware sampler watches, which `views::watched_union` answers and the
//! server's start-up hands to `telemetry::TelemetryBoot::start`.
//!
//! Python: `Router.start_telemetry` builds the sampler's cards as
//! `cards = list(dict.fromkeys(i for svc in self.engines for i in
//! _watched_cards(svc)))` (`serve/router.py` 1382 @ basalt 0db0a4faa) over the
//! engines in order, `self.engines = [r for s in self.services for r in
//! self.replicas_for(s)]` (`serve/router.py` 334): every service in config
//! order, each one's replicas, the primary first. Each engine's own list is
//! `_watched_cards` (`serve/router.py` 119-129): a placed engine's is every
//! placement's cards, each sorted, card 0 where a placement's are unknown; a
//! plain engine's is its `gpu_indices` or `[0]`. The `dict.fromkeys` is the
//! dedup: first seen wins, and the order is the order seen - never a sort.
//!
//! The goldens below are what that Python answers on stub services. The state
//! each one stands up is built on the books by hand, the way `tests/views.rs`
//! and `tests/placements.rs` build a `Core`: the union reads the books and
//! nothing else, so a model that never loaded stands exactly like one that did.
//!
//! ONE ROW IS A DOCUMENTED DIFFERENCE: `gpu_indices_config_order` pins the
//! Rust's sorted set, not the Python's list order (`serve/router.py` 90-97
//! keeps a placement's `gpu_indices` as written). See
//! `gpu_indices_config_order_rust_differs_sorted_set`.

use std::collections::BTreeSet;

use flowtilla_router::api::Setup;
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{Cards, ModelId, Need, PlacementId, ReplicaId, ReplicaState};
use flowtilla_router::driver::Driver;
use flowtilla_router::views;

/// One engine of `model`, cold, on `own_cards` (`None` where the config gave it
/// none): the union reads the books, not the lifecycle (P1), so a cold engine
/// stands for an engine the config placed these cards on.
fn replica(driver: &mut Driver, model: ModelId, own_cards: Cards) -> ReplicaId {
    let replica = driver.core().next_replica();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: own_cards,
        },
    );
    replica
}

/// One written placement on `own_cards` (`None` where they are unknown, R1.7,
/// S6). A placement's cards at the Core already carry its encoder card, folded
/// in as the config built them (S6), so a test that wants an encoder card names
/// it here with the rest.
fn placement(driver: &mut Driver, own_cards: Cards) -> PlacementId {
    let id = driver.core().next_placement();
    driver.core_mut().placements.insert(
        id,
        Placement {
            group: 0,
            cards: own_cards,
            gpu_mode: None,
        },
    );
    id
}

/// A model named `name` over the engines `engines` draws for its id - in the
/// order the config wrote them, the primary first (P1) - with `placements` and
/// `pool` as written (R1.7). The ids come from the core's own counters, so the
/// model ids below run in the order the tests register them, which is the config
/// order the union walks.
fn stand(
    driver: &mut Driver,
    name: &str,
    pool: bool,
    placements: Vec<PlacementId>,
    engines: impl FnOnce(&mut Driver, ModelId) -> Vec<ReplicaId>,
) -> ModelId {
    let model = driver.core().next_model();
    let replicas = engines(driver, model);
    driver.core_mut().models.insert(
        model,
        Model {
            pool,
            ..Model::new(name.to_string(), replicas, placements)
        },
    );
    model
}

/// Golden `one_model_on_card_1_of_2`: one model, one replica on card 1 of a
/// two-card machine. The Python's union is `[1]` - the engine's own
/// `gpu_indices`, and a second card nothing stands on is not watched
/// (`serve/router.py` 119-129, 1382).
#[test]
fn one_model_on_card_1_of_2() {
    let mut driver = Driver::new(Config::default());
    stand(&mut driver, "one", false, Vec::new(), |driver, model| {
        vec![replica(driver, model, Some(BTreeSet::from([1])))]
    });
    assert_eq!(views::watched_union(driver.core()), vec![1]);
}

/// Golden `overlapping_models_first_seen`: model A's replica on card 1, then
/// model B's on cards 0 and 1. The Python's `dict.fromkeys` keeps the FIRST
/// sight of each card and the order it saw them in, so the union is `[1, 0]` -
/// card 1 from A first, then the 0 B adds; the shared 1 is not repeated
/// (`serve/router.py` 1382).
#[test]
fn overlapping_models_first_seen() {
    let mut driver = Driver::new(Config::default());
    stand(&mut driver, "a", false, Vec::new(), |driver, model| {
        vec![replica(driver, model, Some(BTreeSet::from([1])))]
    });
    stand(&mut driver, "b", false, Vec::new(), |driver, model| {
        vec![replica(driver, model, Some(BTreeSet::from([0, 1])))]
    });
    assert_eq!(views::watched_union(driver.core()), vec![1, 0]);
}

/// Golden `placement_without_cards`: one model whose one placement's cards are
/// unknown (`None` at the Core, S6). The Python's `sorted(cards) if cards else
/// [0]` answers `[0]` (`serve/router.py` 127): an unknown placement is watched
/// on card 0, never dropped.
#[test]
fn placement_without_cards() {
    let mut driver = Driver::new(Config::default());
    let unknown = placement(&mut driver, None);
    stand(&mut driver, "placed", false, vec![unknown], |driver, model| {
        vec![replica(driver, model, Some(BTreeSet::from([1])))]
    });
    assert_eq!(views::watched_union(driver.core()), vec![0]);
}

/// Golden `placements_sorted_each`: one model over two placements, the first on
/// cards 2 and 1, the second on card 0. Each placement's cards come out SORTED
/// inside its own placement (`serve/router.py` 127: `sorted(cards)`), so the
/// union is `[1, 2, 0]` - the placements keep their written order, the cards
/// inside each do not.
#[test]
fn placements_sorted_each() {
    let mut driver = Driver::new(Config::default());
    let split = placement(&mut driver, Some(BTreeSet::from([2, 1])));
    let alone = placement(&mut driver, Some(BTreeSet::from([0])));
    stand(&mut driver, "placed", false, vec![split, alone], |driver, model| {
        vec![replica(driver, model, Some(BTreeSet::from([2])))]
    });
    assert_eq!(views::watched_union(driver.core()), vec![1, 2, 0]);
}

/// Golden `pool_replicas_1_then_0`: one pool model, its replicas written on
/// card 1 then card 0. The engines are walked in the order the books keep them,
/// the primary first (`serve/router.py` 334), so the union is `[1, 0]` - NOT
/// `[0, 1]`: nothing sorts the union.
#[test]
fn pool_replicas_1_then_0() {
    let mut driver = Driver::new(Config::default());
    stand(&mut driver, "pool", true, Vec::new(), |driver, model| {
        vec![
            replica(driver, model, Some(BTreeSet::from([1]))),
            replica(driver, model, Some(BTreeSet::from([0]))),
        ]
    });
    assert_eq!(views::watched_union(driver.core()), vec![1, 0]);
}

/// Golden `cardless_replica_position`: three replicas, the first on card 1, the
/// second with no cards of its own (`None`), the third on card 2. The card-less
/// one stands in its POSITION as card 0 (`serve/router.py` 122:
/// `getattr(svc, "gpu_indices", None) or [0]`, read per engine), so the union is
/// `[1, 0, 2]` - not `[1, 2]` with the gap closed, and not `[0]` for the model.
#[test]
fn cardless_replica_position() {
    let mut driver = Driver::new(Config::default());
    stand(&mut driver, "pool", true, Vec::new(), |driver, model| {
        vec![
            replica(driver, model, Some(BTreeSet::from([1]))),
            replica(driver, model, None),
            replica(driver, model, Some(BTreeSet::from([2]))),
        ]
    });
    assert_eq!(views::watched_union(driver.core()), vec![1, 0, 2]);
}

/// Golden `placement_with_vision_card`: one placement on card 1 whose encoder
/// card is 3. At the Core a placement's cards already carry the encoder card,
/// folded in as the config built them (S6), so the placement's entry is `{1, 3}`
/// and the union is `[1, 3]` - the Python's `_placement_cards` adding
/// `vision_gpu` to `gpu_indices` (`serve/router.py` 87-97) is one set here.
#[test]
fn placement_with_vision_card() {
    let mut driver = Driver::new(Config::default());
    let with_vision = placement(&mut driver, Some(BTreeSet::from([1, 3])));
    stand(&mut driver, "placed", false, vec![with_vision], |driver, model| {
        vec![replica(driver, model, Some(BTreeSet::from([1])))]
    });
    assert_eq!(views::watched_union(driver.core()), vec![1, 3]);
}

/// Golden `gpu_indices_config_order`, the one DOCUMENTED DIFFERENCE: a replica
/// configured `[1, 0]`. Python keeps a placement's or engine's `gpu_indices` as
/// the list it was written (`serve/router.py` 90-97: `cards = set(indices)` is
/// a set only inside `_placement_cards`, and the engine's own reading at
/// `serve/router.py` 122 returns `gpu_indices` itself), so Python's union is
/// `[1, 0]`. Rust keeps a replica's cards as a sorted set (`Cards`, S6), so the
/// order a config wrote is gone by the time the union reads it and the row comes
/// out `[0, 1]`. The union's own order - first seen, never sorted - is what the
/// other rows pin; this one pins the set.
#[test]
fn gpu_indices_config_order_rust_differs_sorted_set() {
    let mut driver = Driver::new(Config::default());
    stand(&mut driver, "one", false, Vec::new(), |driver, model| {
        vec![replica(driver, model, Some(BTreeSet::from([1, 0])))]
    });
    assert_eq!(views::watched_union(driver.core()), vec![0, 1]);
}

/// The first two goldens through the PUBLIC door: `Setup` is what the server's
/// start-up builds its books with, and `Setup::watched_cards` is the one place
/// outside the crate reads the union (`serve/router.py` 1382).
#[test]
fn the_public_setup_watches_one_model_on_card_1_of_2() {
    let mut setup = Setup::new(Config::default());
    setup.model("one", 1, Vec::new());
    assert_eq!(setup.watched_cards(), vec![1]);
}

/// The second golden through the public door, with the placement half of the
/// builder: model A on card 1, model B over a placement written on cards 0 and
/// 1. First seen wins, so the union is `[1, 0]`.
#[test]
fn the_public_setup_watches_overlapping_models_first_seen() {
    let mut setup = Setup::new(Config::default());
    setup.model("a", 1, Vec::new());
    let split = setup.placement(0, Some(BTreeSet::from([0, 1])), None);
    setup.model("b", 0, vec![split]);
    assert_eq!(setup.watched_cards(), vec![1, 0]);
}
