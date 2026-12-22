//! Parking at Core level (task 11a): the swap parks an old instead of ending it
//! when the model cache is on (S7), the cache books on the park (R3.2), a parked
//! replica wakes for its next turn (R3.3), a parked copy is ended by evict and by
//! the books of an engine that ended by itself (R3.4), the held cards end one
//! (R3.6, R3.7, T13 step 5b), the stop ends the loaded model before the parked
//! ones, an unload of a parked model evicts it without waking, and a swap failure
//! before the wake returns the target to the cache.
//!
//! Python: `serve/tests/test_parking.py` classes `Parking`, `Off` and `Setting`,
//! ported without HTTP. The translation of that fixture's machinery:
//!
//! * `self.chat(name)` is an `Event::Join` the driver answers: the swap the pass
//!   opens, the old's park (S7) or ending, and the load that follows
//!   (`Rig::settle`), which is the Python's `chat` waiting for its request;
//! * the engine's event log (`("start", name)`, `("sleep", name)`, `("end", name)`,
//!   `("evict", name)`) is the `Effect::StartOp` the core emits, by kind: a `Load`
//!   is a start, a `Park` a sleep, an `Unload` an end and an `Evict` an evict. The
//!   Python's `("wake", name)` is the core's load of a parked replica (S1 step 3's
//!   `load_kind = "wake"`), so a test that asserts a wake reads the state the
//!   replica was in when its load started;
//! * `svc.park_need_mib`, `held_mib` and `park_refusal` are the engine's answers,
//!   which at Core level arrive as the `OpResult` the test sends: `Parked {
//!   held_mib }`, `Refused(reason)` and `Busy`;
//! * `self.router.cache.budget_mib = N` is `Config::cache_mib`, and `parked()` is
//!   the books' keys read as model names;
//! * `self.out.getvalue()` is the `Effect::Log` lines.
//!
//! The RAM-specific tests of this file belong to task 10b and are not repeated
//! here (`docs/plan.md` §6): `Parking::test_low_ram_ends_the_least_recently_used_
//! parked_model` is `tests/ram_room.rs::low_ram_ends_the_least_recently_used_
//! parked_model`, and `Parking::test_guard_evicting_target_around_swap_does_not_
//! crash_and_loads_cold` is `tests/ram_room.rs::
//! a_guard_beat_around_a_swap_never_ends_the_target_and_loads_it_cold`.
//! `Setting::test_unset_is_off_and_prints_nothing` and
//! `Setting::test_a_setting_that_cannot_work_stops_the_start` read
//! `server.model_cache_plan`, which is the server's (task 12a), not the core's;
//! `Setting::test_the_floor_is_the_highest_reserve_and_a_margin_and_the_start_line_
//! says_so` is `tests/ram_room.rs::the_floor_is_the_highest_reserve_plus_a_margin`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unchecked_time_subtraction,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use flowtilla_router::core::state::{Config, OutsideReading, Placement};
use flowtilla_router::core::types::{
    Card, Effect, Event, Generation, ModelId, OpId, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState,
    TurnId, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::park::evict::{self, Unload};

mod common;

use common::{cold_replica, registered_model};

/// The `Parking` fixture's figures: `BUDGET` and `FLOOR` (`serve/tests/
/// test_parking.py` L112-116). `HELD` is what every engine holds parked.
const BUDGET: u64 = 10_000;
const FLOOR: u64 = 3072;
const HELD: u64 = 3000;

// ----------------------------------------------------------------- rig ----

/// The `Parking` fixture: one engine per model, a model cache and a RAM floor.
struct Rig {
    driver: Driver,
    by_name: BTreeMap<&'static str, (ModelId, ReplicaId)>,
    name_of: BTreeMap<ReplicaId, &'static str>,
    /// `REFUSE`: the reason `park_refusal` gives for a model, which at Core level
    /// is the `Refused` answer its park gets.
    refuse: Option<&'static str>,
}

impl Rig {
    /// `Parking::setUp` with the given cache budget (0 is off, as `Router` with no
    /// cache) and the fixture's RAM floor.
    fn new(cache_mib: u64, names: &[&'static str]) -> Self {
        let mut rig = Self {
            driver: Driver::new(Config {
                cache_mib,
                ram_floor_mib: FLOOR,
                ..Config::default()
            }),
            by_name: BTreeMap::new(),
            name_of: BTreeMap::new(),
            refuse: None,
        };
        for name in names {
            rig.add(name);
        }
        rig
    }

    fn add(&mut self, name: &'static str) {
        let model = self.driver.core_mut().next_model();
        let replica = cold_replica(self.driver.core_mut(), model, None);
        registered_model(self.driver.core_mut(), name, model, vec![replica], Vec::new());
        self.by_name.insert(name, (model, replica));
        self.name_of.insert(replica, name);
    }

    fn model(&self, name: &str) -> ModelId {
        self.by_name[name].0
    }

    fn replica(&self, name: &str) -> ReplicaId {
        self.by_name[name].1
    }

    /// `self.parked()`: the books' keys as model names, least recently used first.
    fn parked(&self) -> Vec<&'static str> {
        self.driver
            .core()
            .cache
            .keys()
            .into_iter()
            .map(|replica| self.name_of[replica])
            .collect()
    }

    fn state_of(&self, name: &str) -> ReplicaState {
        self.driver
            .core()
            .replicas
            .get(&self.replica(name))
            .expect("the replica")
            .state
            .clone()
    }

    /// `self.out.getvalue()`: every log line the core wrote, in order.
    fn log(&self) -> String {
        log_of(self.driver.effects())
    }

    /// The engine's event log (`self.events`) as `(model, kind)` pairs, in order.
    fn events(&self) -> Vec<(&'static str, OpKind)> {
        self.driver
            .effects()
            .iter()
            .filter_map(|effect| match effect {
                Effect::StartOp { replica, kind, .. } => Some((self.name_of[replica], *kind)),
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
            .collect()
    }

    /// `self.router.current`, as a name.
    fn current(&self) -> Option<&'static str> {
        let model = self.driver.core().current?;
        self.by_name
            .iter()
            .find(|(_, (id, _))| *id == model)
            .map(|(name, _)| *name)
    }

    /// `self.chat(name)`: a request for `name`, which loads it and is then
    /// released by the engine, so the next request can open a swap (T13 step 7).
    fn chat(&mut self, name: &str) {
        let model = self.model(name);
        let mark = self.driver.mark();
        let turn = self.driver.join(model);
        self.settle(mark);
        self.release(turn);
        self.driver.assert_invariants();
    }

    /// The engine released the request (rule T11): the event that takes its turn
    /// out of the running set.
    fn release(&mut self, turn: TurnId) {
        let lease = match &self.driver.core().turns.get(&turn).expect("the turn").state {
            TurnState::Running { replica, generation } => Some((*replica, *generation)),
            TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => None,
        };
        let Some((replica, generation)) = lease else {
            return;
        };
        self.driver.step(Event::RequestEnded {
            turn,
            replica,
            generation,
            summary: None,
        });
    }

    /// Carry every op the effects since `mark` started to its answer: an old's
    /// park sleeps holding what the fixture says it holds - or refuses, when the
    /// fixture refuses it - an ending ends, a load loads. The Python's `chat`
    /// waits for the request; this waits for the engines.
    fn settle(&mut self, mark: usize) {
        for _ in 0..12 {
            let Some((op, kind, model)) = self.pending(mark) else {
                return;
            };
            let result = match kind {
                OpKind::Park => match self.refuse {
                    Some(reason) => Ok(OpResult::Refused(reason.to_string())),
                    None => Ok(OpResult::Parked {
                        held_mib: held_of(model),
                    }),
                },
                OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
                OpKind::Unload | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => Ok(OpResult::Done),
            };
            self.driver.complete_op(op, result);
            self.driver.assert_invariants();
        }
        panic!("the swap did not settle");
    }

    /// The first op of the effects since `mark` the core is still waiting on.
    fn pending(&self, mark: usize) -> Option<(OpId, OpKind, ModelId)> {
        let started: Vec<OpId> = op_ids(self.driver.effects_since(mark));
        let core = self.driver.core();
        started.into_iter().find_map(|op| {
            let record = core.ops.get(&op)?;
            let model = core.replicas.get(&record.target)?.model;
            Some((op, record.kind, model))
        })
    }

    /// A placement on `card`, made the model's active one (R1.7).
    fn place_on(&mut self, name: &str, card: Card) -> PlacementId {
        let model = self.model(name);
        let placement = self.driver.core_mut().next_placement();
        self.driver.core_mut().placements.insert(
            placement,
            Placement {
                group: 0,
                cards: Some(BTreeSet::from([card])),
                gpu_mode: None,
            },
        );
        self.driver.core_mut().models.get_mut(&model).expect("the model").active = Some(placement);
        placement
    }

    /// An outside process holding more than `outside_mib` on `card`, which makes
    /// the router unable to use it (rule R1.1, `_kept_from`).
    fn outside_holds(&mut self, card: Card) {
        let at = self.driver.now();
        self.driver.core_mut().outside.insert(
            card,
            OutsideReading {
                at,
                procs: vec![(4242, 20_000 * 1024)],
            },
        );
    }
}

// ------------------------------------------------------------- Parking ----

/// Python: tests/test_parking.py::Parking::test_a_model_swapped_away_from_sleeps_and_wakes_for_its_next_turn
///
/// adapted: the Python's `("wake", "A")` is the engine's `wake`; at Core level the
/// wake of a parked replica is the load the swap opens on it (S1 step 3's
/// `load_kind = "wake"`), so the order is asserted as starts and sleeps and the
/// wake is read off what the books held when it started.
#[test]
fn a_model_swapped_away_from_sleeps_and_wakes_for_its_next_turn() {
    let mut rig = Rig::new(BUDGET, &["A", "B", "C"]);
    for name in ["A", "B", "A"] {
        rig.chat(name);
    }
    assert_eq!(
        rig.events(),
        vec![
            ("A", OpKind::Load),
            ("A", OpKind::Park),
            ("B", OpKind::Load),
            ("B", OpKind::Park),
            ("A", OpKind::Load),
        ],
        "start A, sleep A, start B, sleep B, and A's wake is a load"
    );
    assert_eq!(rig.parked(), vec!["B"], "A woke for its next turn");
    assert!(
        rig.log()
            .contains("parked A: 2.9 GiB in RAM, 2.9 GiB of 9.8 GiB parked"),
        "the park says what it holds and what is parked: {}",
        rig.log()
    );
}

/// Python: tests/test_parking.py::Parking::test_models_report_what_they_hold_parked
///
/// adapted: the `/v1/models` rows are the views' (task 13) and `views.rs` is not
/// this task's; what is ported is the reading the row is built from - the books
/// name what each parked replica holds and say nothing of a model that never
/// loaded.
#[test]
fn models_report_what_they_hold_parked() {
    let mut rig = Rig::new(BUDGET, &["A", "B", "C"]);
    rig.chat("A");
    rig.chat("B");
    let core = rig.driver.core();
    assert_eq!(core.cache.held_mib(&rig.replica("A")), Some(HELD), "A is parked");
    assert_eq!(core.cache.held_mib(&rig.replica("B")), None, "B is the one loaded");
    assert_eq!(core.cache.held_mib(&rig.replica("C")), None, "C never loaded");
}

/// Python: tests/test_parking.py::Parking::test_the_least_recently_used_is_ended_when_the_budget_is_full
#[test]
fn the_least_recently_used_is_ended_when_the_budget_is_full() {
    let mut rig = Rig::new(5000, &["A", "B", "C"]);
    for name in ["A", "B", "C"] {
        rig.chat(name);
    }
    assert!(
        rig.events().contains(&("A", OpKind::Evict)),
        "the budget needed an eviction: {:?}",
        rig.events()
    );
    assert_eq!(rig.parked(), vec!["B"], "the least recently used went");
    assert!(
        rig.log().contains("unparked A: the budget needs"),
        "the eviction says why: {}",
        rig.log()
    );
}

/// Python: adapted: rule R3.1's LRU order under a budget that fits three parked
/// models. `Parking::test_the_least_recently_used_is_ended_when_the_budget_is_full`
/// runs at 5000 MiB, where one park fits and the books never hold more than one
/// copy, so the least and the most recently used cannot be told apart; at 9000 MiB
/// the fifth park evicts the least recently used of three.
#[test]
fn the_least_recently_used_goes_first_when_three_fit() {
    let mut rig = Rig::new(9000, &["A", "B", "C", "D", "E"]);
    for name in ["A", "B", "C", "D", "E"] {
        rig.chat(name);
    }
    assert_eq!(
        rig.parked(),
        vec!["B", "C", "D"],
        "A went first and E is the most recent: {:?}",
        rig.events()
    );
    assert!(
        rig.events().contains(&("A", OpKind::Evict)),
        "the least recently used is the one ended: {:?}",
        rig.events()
    );
    assert!(
        rig.log().contains("unparked A: the budget needs"),
        "and the line names the model that needed the room: {}",
        rig.log()
    );
}

/// Python: tests/test_parking.py::Parking::test_a_model_over_the_whole_budget_is_ended_and_says_so
#[test]
fn a_model_over_the_whole_budget_is_ended_and_says_so() {
    let mut rig = Rig::new(2000, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    assert_eq!(rig.parked(), Vec::<&'static str>::new(), "nothing fits the budget");
    assert!(
        rig.events().contains(&("A", OpKind::Unload)),
        "A was ended, not parked: {:?}",
        rig.events()
    );
    assert!(
        rig.log()
            .contains("not parked: A: it holds 2.9 GiB, over the 2.0 GiB budget, ended"),
        "the model says why: {}",
        rig.log()
    );
}

/// Python: tests/test_parking.py::Parking::test_a_ram_refusal_ends_the_model_and_says_why
#[test]
fn a_ram_refusal_ends_the_model_and_says_why() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    // `REFUSE = {"A": "RAM: 100 MiB free"}`: `park_refusal` says why, so `fits`
    // refuses and the engine's park comes back refused.
    rig.chat("A");
    rig.refuse = Some("RAM: 100 MiB free");
    rig.chat("B");
    rig.refuse = None;
    assert_eq!(rig.parked(), Vec::<&'static str>::new(), "A could not be held asleep");
    assert_eq!(
        rig.events()
            .iter()
            .filter(|(name, kind)| *name == "A" && *kind == OpKind::Unload)
            .count(),
        1,
        "A was ended once: {:?}",
        rig.events()
    );
    assert!(
        rig.log().contains("not parked: A: RAM: 100 MiB free, ended"),
        "the model says why: {}",
        rig.log()
    );
}

/// Python: adapted: rule S7's busy retry (`_park` L1546-1552, `PARK_BUSY_WAIT_S`),
/// which no Python test in `test_parking.py` drives: `svc.park` answering "busy"
/// is retried inside its bound, and the swap goes on once it sleeps.
#[test]
fn a_busy_park_is_retried_within_its_bound() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    rig.chat("A");
    let mark = rig.driver.mark();
    rig.driver.join(rig.model("B"));
    let park = op_of(rig.driver.effects_since(mark), OpKind::Park).expect("the swap parks the old");
    rig.driver.complete_op(park, Ok(OpResult::Busy));
    assert!(
        op_of(rig.driver.effects_since(mark), OpKind::Park).is_some(),
        "a busy park is retried: {:?}",
        rig.driver.effects_since(mark)
    );
    rig.settle(mark);
    assert_eq!(rig.parked(), vec!["A"], "the retry parked it");
    assert_eq!(rig.current(), Some("B"));
    rig.driver.assert_invariants();
}

/// Python: tests/test_parking.py::Parking::test_a_parked_engine_that_ended_by_itself_leaves_the_books
#[test]
fn a_parked_engine_that_ended_by_itself_leaves_the_books() {
    let mut rig = Rig::new(BUDGET, &["A", "B", "C"]);
    rig.chat("A");
    rig.chat("B");
    // `self.engines["A"].up = False`: the process went. The registry takes the pid
    // tree that named it (rule R1.2) and parking takes its book (R3.4's `prune`).
    let pid = 4242;
    let replica = rig.replica("A");
    rig.driver.core_mut().pids.insert(replica, vec![pid]);
    rig.driver.step(Event::ProcessExited {
        pid,
        generation: Generation::default(),
    });
    assert_eq!(rig.parked(), Vec::<&'static str>::new(), "the dead copy left the books");
    assert!(
        rig.log().contains("unparked A: its engine ended"),
        "and said so: {}",
        rig.log()
    );
    rig.chat("C");
    assert_eq!(rig.parked(), vec!["B"], "and nothing parked A again");
    rig.chat("A");
    assert_eq!(
        rig.events()
            .iter()
            .filter(|(name, kind)| *name == "A" && *kind == OpKind::Load)
            .count(),
        2,
        "A started twice: {:?}",
        rig.events()
    );
}

/// Python: tests/test_parking.py::Parking::test_stopping_ends_the_loaded_model_before_the_parked_ones
///
/// adapted: `Router.stop` is task 5e's `schedule::on_stop`, which is a stub; what
/// is ported is the order the parked half of it closes in (R3.4's test list),
/// which [`evict::stop_order`] gives.
#[test]
fn stopping_ends_the_loaded_model_before_the_parked_ones() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    for name in ["A", "B"] {
        rig.chat(name);
    }
    let order = evict::stop_order(rig.driver.core());
    let names: Vec<&'static str> = order.iter().map(|replica| rig.name_of[replica]).collect();
    assert_eq!(
        names,
        vec!["B", "A"],
        "the loaded model ends first, so the parked one gets its VRAM back to exit"
    );
}

/// Python: tests/test_parking.py::Parking::test_swap_failure_before_wake_returns_target_to_cache
///
/// adapted: the Python's `parked` map is a local of `_swap`, and the core's claim
/// takes the parked target out of the books at S1 step 2, where the figure it held
/// is lost to the core (`tests/ram_room.rs`'s rig documents the same, and `Swap`
/// may not grow a field in this task), so the book comes back with the figure the
/// cache still has and says so in the log. What is ported is the outcome the map
/// buys: the target is back in the books, asleep, and `current` is still the old.
/// The `parked_mib` row that reads the figure back is the views' (task 13).
#[test]
fn swap_failure_before_wake_returns_target_to_cache() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    assert_eq!(rig.parked(), vec!["A"]);

    // The swap back to A: A's copy leaves the books and is claimed for its wake,
    // and the old B's park is refused - which ends B, and B's ending fails.
    let mark = rig.driver.mark();
    rig.driver.join(rig.model("A"));
    let refusal = op_of(rig.driver.effects_since(mark), OpKind::Park).expect("the swap parks the old");
    rig.driver
        .complete_op(refusal, Ok(OpResult::Refused("RAM: 100 MiB free".to_string())));
    let ending = op_of(rig.driver.effects_since(mark), OpKind::Unload).expect("the refusal ends the old");
    rig.driver.complete_op(
        ending,
        Err(Outcome::EngineStuck {
            message: "still releasing".to_string(),
        }),
    );

    assert_eq!(rig.current(), Some("B"), "the swap failed, so B is still current");
    assert!(
        rig.driver.core().cache.contains(&rig.replica("A")),
        "the target went back to the books: {:?}",
        rig.parked()
    );
    assert!(
        matches!(rig.state_of("A"), ReplicaState::Parked { .. }),
        "and it is still asleep: {:?}",
        rig.state_of("A")
    );
    assert!(
        rig.log().contains("failed before the wake"),
        "the hand-back says so: {}",
        rig.log()
    );
}

/// A9 (phase-1 closing, `docs/plan.md` §7): the swap wakes a parked replica with
/// a `Load` under `LoadKind::Wake` (S1 step 3) - there is no `OpKind::Wake` any
/// more (task A9 removed it; the answer it folded was unreachable, and it re-parked
/// a failed wake with the 0 the `Waking` state carries, under-counting the books).
/// The sleep module owns `WakeFromSleep`, and a swap that fails before the wake
/// hands the book back through `return_claimed_wakes` with the figure `Swap::waking`
/// kept. This test pins the wake flow's shape: a request for a parked model wakes
/// it - a load, not a separate op kind - and the model is current again.
#[test]
fn a_parked_replicas_wake_is_a_load() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    assert_eq!(rig.parked(), vec!["A"], "the swap to B parked A");
    // The request that follows wakes A's parked copy: the swap claims it for its
    // wake as a `Load` under `LoadKind::Wake` (S1 step 3), and A is current again.
    rig.chat("A");
    assert_eq!(rig.current(), Some("A"), "A woke for its next turn");
}

/// A9 (phase-1 closing, `docs/plan.md` §7), the figure half: a swap that fails
/// before the wake hands the claimed parked replica back to the books with the
/// figure it held - the R3.3 hand-back (`return_claimed_wakes`, reading the figure
/// the claim kept in `Swap::waking`) - not the 0 the removed `OpKind::Wake` answer
/// read from the `Waking` state. This is the plant's guard: give `wake::credit` the
/// 0 and this fails, the under-count A9 describes.
#[test]
fn a_swap_that_fails_before_the_wake_returns_the_book_with_the_figure_it_held() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    assert_eq!(rig.parked(), vec!["A"], "the swap to B parked A holding HELD");
    // The swap back to A claims A's parked copy for its wake; the old B's park is
    // refused, which ends B, and B's ending fails - so the swap fails before A's
    // wake starts and A's claimed book must come back.
    let mark = rig.driver.mark();
    rig.driver.join(rig.model("A"));
    let refusal = op_of(rig.driver.effects_since(mark), OpKind::Park).expect("the swap parks the old");
    rig.driver
        .complete_op(refusal, Ok(OpResult::Refused("RAM: 100 MiB free".to_string())));
    // The claim took A's parked copy out of the books at S1 step 2 and kept the
    // figure in `Swap::waking`; the book is gone until the hand-back returns it.
    assert!(
        !rig.driver.core().cache.contains(&rig.replica("A")),
        "the claim took A's book out: {:?}",
        rig.parked()
    );
    let ending = op_of(rig.driver.effects_since(mark), OpKind::Unload).expect("the refusal ends the old");
    rig.driver.complete_op(
        ending,
        Err(Outcome::EngineStuck {
            message: "still releasing".to_string(),
        }),
    );
    assert_eq!(
        rig.driver.core().cache.held_mib(&rig.replica("A")),
        Some(HELD),
        "the book comes back with the figure A held, not 0: {}",
        rig.log()
    );
}

/// Python: tests/test_parking.py::Parking::test_unloading_a_parked_model_evicts_it_without_waking_and_keeps_current
///
/// adapted: `Router.unload` is task 5a's `schedule::on_unload`, a stub; the parked
/// half of it is [`evict::unload_parked`], which is what this test drives. The
/// engine's `unload`/`close` mocks asserting "must not resume a parked model" are
/// the absence of any load on the parked replica.
#[test]
fn unloading_a_parked_model_evicts_it_without_waking_and_keeps_current() {
    for name in ["A", "C"] {
        let mut rig = Rig::new(BUDGET, &["A", "B", "C"]);
        rig.chat(name);
        rig.chat("B");
        assert_eq!(rig.parked(), vec![name]);

        let model = rig.model(name);
        let replica = rig.replica(name);
        let mut effects = Vec::new();
        let now = rig.driver.now();
        let answer = evict::unload_parked(rig.driver.core_mut(), model, None, now, &mut effects);
        assert_eq!(answer, Some(Unload::Unloaded), "the parked model unloaded");
        rig.driver.assert_invariants();
        assert_eq!(rig.parked(), Vec::<&'static str>::new(), "and it is out of the books");
        assert!(
            kinds_of(&effects).contains(&OpKind::Evict),
            "an evict, not a wake: {effects:?}"
        );
        assert!(
            !kinds_of(&effects).contains(&OpKind::Load),
            "the parked model was never resumed: {effects:?}"
        );
        assert_eq!(rig.current(), Some("B"), "B is still current");
        assert!(matches!(rig.state_of("B"), ReplicaState::Resident { .. }));
        let _ = replica;
    }
}

/// Python: tests/test_parking.py::Parking::test_unloading_the_active_model_clears_current
///
/// adapted: the active model's unload is task 5a's `schedule::on_unload`, a stub;
/// what is ported is the parked half of it - unloading the model that is loaded
/// leaves the parked copy alone, in the books and asleep.
#[test]
fn unloading_the_active_model_clears_current() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    assert_eq!(rig.current(), Some("B"));
    assert_eq!(rig.parked(), vec!["A"]);

    let model = rig.model("B");
    let mut effects = Vec::new();
    let now = rig.driver.now();
    let answer = evict::unload_parked(rig.driver.core_mut(), model, None, now, &mut effects);
    assert_eq!(answer, None, "B is not parked");
    assert_eq!(rig.parked(), vec!["A"], "the parked copy was left alone");
    assert!(matches!(rig.state_of("A"), ReplicaState::Parked { .. }));
}

/// Python: tests/test_parking.py::Parking::test_idle_unload_on_a_parked_model_respects_idle_for_and_evicts
///
/// adapted: as above, the parked half of `Router.unload` with `idle_for`; the
/// Python's `start_idle_unload` thread is the core's `Tick` (rule F10, M4) and
/// `tests/idle_sleep.rs` owns the idle check itself.
#[test]
fn idle_unload_on_a_parked_model_respects_idle_for_and_evicts() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    let bound = Duration::from_secs(60);
    let model = rig.model("A");

    // The model served inside the bound: busy, and still parked.
    rig.driver
        .core_mut()
        .models
        .get_mut(&model)
        .expect("the model")
        .last_request_at = Some(rig.driver.now());
    let mut effects = Vec::new();
    let now = rig.driver.now();
    let answer = evict::unload_parked(rig.driver.core_mut(), model, Some(bound), now, &mut effects);
    assert_eq!(answer, Some(Unload::Busy), "it served inside the bound");
    assert_eq!(rig.parked(), vec!["A"]);

    // Outside it: evicted without waking, and the log says the idle bound.
    rig.driver
        .core_mut()
        .models
        .get_mut(&model)
        .expect("the model")
        .last_request_at = Some(rig.driver.now() - Duration::from_secs(120));
    let mut effects = Vec::new();
    let now = rig.driver.now();
    let answer = evict::unload_parked(rig.driver.core_mut(), model, Some(bound), now, &mut effects);
    assert_eq!(answer, Some(Unload::Unloaded));
    rig.driver.assert_invariants();
    assert!(
        kinds_of(&effects).contains(&OpKind::Evict),
        "an evict, not a wake: {effects:?}"
    );
    assert!(!kinds_of(&effects).contains(&OpKind::Load), "and not a wake");
    assert_eq!(rig.parked(), Vec::<&'static str>::new());
    assert_eq!(rig.current(), Some("B"));
    assert!(
        log_of(&effects).contains("unparked A: idle 60 s"),
        "the eviction says the bound: {}",
        log_of(&effects)
    );
}

/// Python: adapted: rule R3.7's `_end_held_parked` and T13 step 5b, whose Python
/// tests (`CardHoldParked::*`, a guard thread and a worker in a subprocess) are
/// the card-choice tree's and are not in `test_parking.py`. What is ported is the
/// rule: a parked copy on a card the router may not use is ended, and nothing
/// wakes it on that card.
#[test]
fn a_parked_model_on_a_held_card_is_dropped_and_not_woken() {
    let mut rig = Rig::new(BUDGET, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    assert_eq!(rig.parked(), vec!["A"]);
    assert!(
        !evict::held_parked(rig.driver.core(), rig.model("A")),
        "no card is held"
    );

    // A placement on card 0 becomes the model's active one, and an outside process
    // takes the card (rule R1.1): the parked copy may not wake back onto it.
    let card = 0u32;
    rig.place_on("A", card);
    rig.outside_holds(card);
    rig.driver.assert_invariants();
    assert!(evict::held_parked(rig.driver.core(), rig.model("A")));

    let model = rig.model("A");
    let mut effects = Vec::new();
    let now = rig.driver.now();
    evict::end_held_parked(rig.driver.core_mut(), model, now, &mut effects);
    rig.driver.assert_invariants();
    assert!(
        log_of(&effects).contains("unparked A: its cards are held"),
        "the copy says why: {}",
        log_of(&effects)
    );
    assert!(kinds_of(&effects).contains(&OpKind::Evict), "{effects:?}");
    assert!(
        !kinds_of(&effects).contains(&OpKind::Load),
        "the parked copy was not woken on a held card: {effects:?}"
    );
}

/// Python: tests/test_parking.py::Setting (R3.1): the books' budget is the
/// `Config`'s from the start. `self.router.cache.budget_mib = N` is
/// `Config::cache_mib`, so a core built with a budget carries it on its books
/// before anything parks, and one built without carries 0 - off (M-C2 item 4:
/// `Core::new` sets the figure and `park::budget` no longer syncs it at every
/// entry).
#[test]
fn the_books_start_at_the_configured_budget() {
    let driver = Driver::new(Config {
        cache_mib: 9 * 1024,
        ..Config::default()
    });
    assert_eq!(
        driver.core().cache.budget_mib,
        9 * 1024,
        "the books carry the config's figure from the start"
    );
    assert!(driver.core().cache.entries.is_empty(), "and nothing is parked");
    let off = Driver::new(Config::default());
    assert_eq!(off.core().cache.budget_mib, 0, "0 is off (R3.1)");
}

// ---------------------------------------------------------------- Off ----

/// Python: tests/test_parking.py::Off::test_without_a_cache_a_swap_ends_the_engine_and_the_rows_say_nothing_of_parking
#[test]
fn without_a_cache_a_swap_ends_the_engine_and_the_rows_say_nothing_of_parking() {
    let mut rig = Rig::new(0, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    assert!(
        rig.events().contains(&("A", OpKind::Unload)),
        "the swap ended A: {:?}",
        rig.events()
    );
    assert!(
        !rig.events().iter().any(|(_, kind)| *kind == OpKind::Park),
        "and nothing was parked: {:?}",
        rig.events()
    );
    assert_eq!(rig.driver.core().cache.budget_mib, 0, "the cache is off");
    assert!(rig.parked().is_empty(), "and the books are empty");
    assert_eq!(rig.current(), Some("B"));
}

// ------------------------------------------------------------- helpers ----

/// `svc.park_need_mib` / `held_mib`: the fixture's figure, which every engine of
/// it holds parked (`HELD`).
fn held_of(model: ModelId) -> u64 {
    let _ = model;
    HELD
}

/// The ops an effect list started, by kind: the engine's event log for a call the
/// test made itself rather than through the driver.
fn kinds_of(effects: &[Effect]) -> Vec<OpKind> {
    effects.iter().filter_map(op_kind).collect()
}

/// The kind an effect starts, or `None`.
fn op_kind(effect: &Effect) -> Option<OpKind> {
    match effect {
        Effect::StartOp { kind, .. } => Some(*kind),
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
    }
}

/// The log lines an effect list carries.
fn log_of(effects: &[Effect]) -> String {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Log { line } => Some(line.as_str()),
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
        .collect::<Vec<_>>()
        .join("\n")
}

/// Every op id in `effects`, in order (design.md §4.1).
fn op_ids(effects: &[Effect]) -> Vec<OpId> {
    effects.iter().filter_map(op_id).collect()
}

/// The op id an effect names, or `None`.
fn op_id(effect: &Effect) -> Option<OpId> {
    match effect {
        Effect::StartOp { op, .. } => Some(*op),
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
    }
}

/// The op of `kind` in `effects`, or `None` (design.md §4.1).
fn op_of(effects: &[Effect], kind: OpKind) -> Option<OpId> {
    effects.iter().find_map(|effect| match effect {
        Effect::StartOp { op, kind: at, .. } if *at == kind => Some(*op),
        Effect::StartOp { .. }
        | Effect::Reply(_)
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
}
