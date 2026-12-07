//! Card usability at the Core level (`docs/plan.md` §6, task 7b): which cards the
//! router may use at all, ported from `serve/tests/test_router.py` class
//! `OutsideCards`.
//!
//! The Python drives a whole router over HTTP and replaces `router.processes` and
//! `router.free_mib` with two fakes. Here both are one `Snapshot`, sent as the `Event::Hw`
//! the sampler sends, because that is the Core's only reading of the machine: the
//! Python's `fuller(card)` (the free MiB) and `taken(card, mib, pid)` (its process
//! list) are one card's free MiB and rows of one reading. A process whose memory NVML
//! will not report is listed with its amount unknown (`used_mib: None`,
//! `flowtilla_hw::nvml`, rule R1.2); the Core counts an unknown amount as no row at
//! all, so the card is not taken - the twin of the Python's `outside[card] = [(pid, None)]`
//! is a card whose row holds no priced memory, or a card with no reading at all (R1.11).
//!
//! `schedule` does not call `choice::nowhere` yet (the worker is task 5b), so the tests
//! call it where the Python's `place` and the worker do. What a chosen card drains is
//! the swap's (rule S5, task 5b): a port asserts which card the router chose and that
//! the kept one was left, not which old the swap ended.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;

use flowtilla_hw::hardware::{CardReading, GpuProcess, Snapshot};
use flowtilla_router::bounds::{NVML_PROCESSES_PER_CARD, QUEUE_DEADLINE, WORKER_BACKOFF_S};
use flowtilla_router::choice::{self, Reason};
use flowtilla_router::core::state::{Config, Model, OutsideReading, Placement, Replica};
use flowtilla_router::core::types::{
    Effect, Event, Hold, HoldState, ModelId, Need, PlacementId, ReplicaId, ReplicaState, Turn, TurnKind, TurnState,
};
use flowtilla_router::driver::Driver;

/// A GiB in MiB, as the Python's `10 * 1024` figures read.
const GIB: u64 = 1024;

/// What a card has free where the test does not care (`Base.setUp`'s fake).
const FREE_MIB: u64 = 40 * GIB;

/// The free MiB of the card `OutsideCards.fuller` makes the dearer one.
const THE_FULLER_MIB: u64 = 90 * GIB;

/// The free MiB of the other card of `OutsideCards.fuller`.
const THE_LESSER_MIB: u64 = 10 * GIB;

/// The total of a card, which no rule of this file reads.
const TOTAL_MIB: u64 = 80 * GIB;

/// The pid of the process the Python's `taken` puts on a card by default.
const OUTSIDE_PID: u32 = 4242;

/// The pid of an engine the router started, and of its vision sidecar (rule
/// R1.2 `_own_pids`): neither is an outside process, and a sidecar is only ever
/// in the pid tree the `Spawned` reported, never in a replica's state.
const MAIN_PID: u32 = 4243;
const SIDECAR_PID: u32 = 4244;

/// The four models of `OutsideCards.make_router`.
struct Table {
    /// `A`: `gpu_indices = [0]`, no placements.
    a: ModelId,
    /// `B`: `gpu_indices = [1]`, no placements.
    b: ModelId,
    /// `C`: `"gpu": "any"` over the two cards, both in group 0.
    c: ModelId,
    /// `G`: one placement on card 1 only.
    g: ModelId,
    /// C's placements.
    c_placements: Vec<PlacementId>,
}

/// A router with the four models of `OutsideCards.make_router`, `outside_mib` at its
/// default and nothing else: no residents, no turns, no reading.
fn table() -> (Driver, Table) {
    table_with(Config {
        co_resident: true,
        ..Config::default()
    })
}

/// The same, with the config a test asks for.
fn table_with(config: Config) -> (Driver, Table) {
    let mut driver = Driver::new(config);
    let a = add(&mut driver, "A", Some(0), &[], None).0;
    let b = add(&mut driver, "B", Some(1), &[], None).0;
    let (c, c_placements) = add(&mut driver, "C", None, &[&[0], &[1]], Some(&[0, 0]));
    let g = add(&mut driver, "G", None, &[&[1]], None).0;
    (
        driver,
        Table {
            a,
            b,
            c,
            g,
            c_placements,
        },
    )
}

/// Write a model with its one replica and, for each card set of `on`, one placement in
/// the group `groups` gives it - the Python's `self.svcs["A"].gpu_indices = [0]` for a
/// model with no placements and `Base.placed` for one with. `own` is the card a model
/// with no placements reports.
fn add(
    driver: &mut Driver,
    name: &str,
    own: Option<u32>,
    on: &[&[u32]],
    groups: Option<&[usize]>,
) -> (ModelId, Vec<PlacementId>) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            cards: own.map(|card| BTreeSet::from([card])),
            model,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            state: ReplicaState::Cold,
        },
    );
    let mut placements: Vec<PlacementId> = Vec::new();
    for (index, set) in on.iter().enumerate() {
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            Placement {
                cards: Some(set.iter().copied().collect()),
                gpu_mode: None,
                group: groups.map_or(index, |group| group[index]),
            },
        );
        placements.push(placement);
    }
    core.models.insert(
        model,
        Model {
            name: name.to_string(),
            replicas: vec![replica],
            placements: placements.clone(),
            pool: false,
            active: None,
            external_sleep: false,
            last_request_at: None,
            sleep_refused_at: None,
        },
    );
    (model, placements)
}

/// A model of one placement whose cards are unknown (rule S6), so it is judged on what
/// the router can name (R1.11).
fn add_unknown(driver: &mut Driver, name: &str) -> ModelId {
    let core = driver.core_mut();
    let model = core.next_model();
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            cards: None,
            gpu_mode: None,
            group: 0,
        },
    );
    core.models.insert(
        model,
        Model {
            name: name.to_string(),
            replicas: Vec::new(),
            placements: vec![placement],
            pool: false,
            active: None,
            external_sleep: false,
            last_request_at: None,
            sleep_refused_at: None,
        },
    );
    model
}

/// One card of a reading: its free MiB, the rows NVML gave for it, and whether it
/// could list them at all. `rows: None` is a card whose process list NVML could not
/// read (rule R1.2: the card is then never taken); a row's memory is `None` where
/// NVML lists the process but cannot read what it holds (R1.2: the row is there, the
/// amount is not).
struct Read {
    card: u32,
    free: u64,
    rows: Option<Vec<(u32, Option<u64>)>>,
}

/// One card of a reading, with `(pid, MiB)` rows in the order the reader listed
/// them; every amount is priced.
fn read(card: u32, free: u64, rows: &[(u32, u64)]) -> Read {
    Read {
        card,
        free,
        rows: Some(rows.iter().map(|&(pid, mib)| (pid, Some(mib))).collect()),
    }
}

/// One card of a reading whose process list NVML could not price: the rows are
/// listed with their memory unknown (`used_mib: None`), as the Python's
/// `outside[card] = [(pid, None)]` does in
/// `OutsideCards::test_a_card_nvml_cannot_read_is_not_taken`.
fn read_unpriced(card: u32, free: u64, rows: &[(u32, Option<u64>)]) -> Read {
    Read {
        card,
        free,
        rows: Some(rows.to_vec()),
    }
}

/// One card whose process list NVML could not read at all (`processes: None`,
/// `flowtilla_hw::nvml`): rule R1.2 reads an unreadable list as nobody holding the
/// card, so it is never taken.
fn read_no_list(card: u32, free: u64) -> Read {
    Read { card, free, rows: None }
}

/// Send a reading of the machine as the `Hw` event the sampler sends (rules R1.2,
/// R1.3). A card left out has no reading at all, which is the most free and nobody
/// holding it (R1.11).
fn sample(driver: &mut Driver, cards: &[Read]) {
    let taken_at = driver.now();
    let readings = cards
        .iter()
        .map(|at| CardReading {
            cuda_index: Some(at.card),
            free_mib: Some(at.free),
            nvml_index: at.card,
            processes: at.rows.as_deref().map(|rows| {
                rows.iter()
                    .map(|&(pid, used_mib)| GpuProcess { pid, used_mib })
                    .collect()
            }),
            total_mib: Some(TOTAL_MIB),
        })
        .collect();
    driver.step(Event::Hw(Snapshot {
        available_ram_mib: Some(64 * 1024),
        cards: readings,
        taken_at,
    }));
}

/// The model has loaded and its request answered (the Python's `chat`): placed where
/// the router picked (rule R1.8), its engine's process up, the choice spent and the
/// round-robin moved past it (rules R1.9, R1.6). Nothing of it is running.
fn resident(driver: &mut Driver, model: ModelId) {
    choice::place(driver.core_mut(), model, &[]);
    let engine = driver
        .core()
        .models
        .get(&model)
        .and_then(|entry| entry.replicas.first())
        .copied()
        .expect("every model of this file has a replica");
    let generation = driver.core_mut().next_generation();
    let standing = driver.core().models[&model].active;
    let core = driver.core_mut();
    core.replicas.get_mut(&engine).expect("the replica").state = ReplicaState::Resident {
        draining: None,
        drain_deadline: None,
        generation,
        pid: Some(engine_pid(engine)),
        placement: standing,
    };
    core.current = Some(model);
    core.residents.push(model);
    choice::end_choice(core, model);
    choice::round_up(core, model);
}

/// A process id no other replica claims, so the pid invariant holds.
fn engine_pid(engine: ReplicaId) -> u32 {
    900 + u32::try_from(engine.0).expect("a test's replica ids stay far below 2^32")
}

/// The model's first engine, the primary (P1).
fn first_replica(driver: &Driver, model: ModelId) -> ReplicaId {
    driver
        .core()
        .models
        .get(&model)
        .and_then(|entry| entry.replicas.first().copied())
        .expect("the model has a replica")
}

/// The pid the model's resident engine reports - what
/// `self.engines["B"].proc = mock.Mock(pid=4242)` is to the Python.
fn set_engine_pid(driver: &mut Driver, model: ModelId, pid: u32) {
    let engine = driver
        .core()
        .replicas
        .iter()
        .find(|(_, entry)| entry.model == model && matches!(entry.state, ReplicaState::Resident { .. }))
        .map(|(replica, _)| *replica)
        .expect("the model is resident");
    if let Some(entry) = driver.core_mut().replicas.get_mut(&engine) {
        if let ReplicaState::Resident { pid: at, .. } = &mut entry.state {
            *at = Some(pid);
        }
    }
}

/// The placement the model's engine stands on.
fn active(driver: &Driver, model: ModelId) -> Option<PlacementId> {
    driver.core().models.get(&model).and_then(|entry| entry.active)
}

/// A card reserved for work outside the router (rule R2.1), booked and standing in the
/// queue for its drain, held by `holder`: the stand-in model, the turn it sits in and
/// the hold in one step.
fn booked_hold(driver: &mut Driver, card: u32, holder: &str) {
    let now = driver.now();
    let core = driver.core_mut();
    let stand_in = core.next_model();
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            error: None,
            holds: false,
            kind: TurnKind::HoldTurn,
            model: stand_in,
            own_generation: false,
            prefix: String::new(),
            session: None,
            state: TurnState::Queued {
                at: now,
                deadline: now + QUEUE_DEADLINE,
            },
        },
    );
    core.queue.push_back(turn);
    core.next_deadline.get_or_insert(now + WORKER_BACKOFF_S);
    let hold = core.next_hold();
    core.holds.insert(
        hold,
        Hold {
            cards: BTreeSet::from([card]),
            holder: holder.to_string(),
            model: stand_in,
            pid: None,
            reason: None,
            state: HoldState::Booked,
            turn,
        },
    );
}

/// The lines the core logged, in order.
fn lines(effects: &[Effect]) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| {
            if let Effect::Log { line } = effect {
                Some(line.clone())
            } else {
                None
            }
        })
        .collect()
}

/// Python: tests/test_router.py::OutsideCards::test_a_card_an_outside_process_holds_is_left_alone
///
/// Rule R1.1(b): card 1 holds 10 GiB of an outside process, so the router leaves it
/// although it is by far the fuller, and C loads on card 0.
#[test]
fn a_card_an_outside_process_holds_is_left_alone() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[
            read(0, THE_LESSER_MIB, &[]),
            read(1, THE_FULLER_MIB, &[(OUTSIDE_PID, 10 * 1024)]),
        ],
    );
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[0]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OutsideCards::test_with_outside_mib_zero_a_taken_card_is_chosen_normally
///
/// Rule R1.1(b): `outside_mib = 0` turns the detection off, so the fuller card wins as
/// it does with nobody on it.
#[test]
fn with_outside_mib_zero_a_taken_card_is_chosen_normally() {
    let (mut driver, table) = table_with(Config {
        co_resident: true,
        outside_mib: 0,
        ..Config::default()
    });
    sample(
        &mut driver,
        &[
            read(0, THE_LESSER_MIB, &[]),
            read(1, THE_FULLER_MIB, &[(OUTSIDE_PID, 10 * 1024)]),
        ],
    );
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OutsideCards::test_the_resident_on_the_free_card_is_drained_and_the_taken_one_left
///
/// adapted: which old the chosen card drains is the swap's (rule S5, task 5b), so this
/// asserts what 7b decides: C takes card 0, whose resident A is the one the swap ends,
/// and the taken card 1 is kept - so nothing is ever drained on it.
#[test]
fn the_resident_on_the_free_card_is_drained_and_the_taken_one_left() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[
            read(0, THE_LESSER_MIB, &[]),
            read(1, THE_FULLER_MIB, &[(OUTSIDE_PID, 10 * 1024)]),
        ],
    );
    resident(&mut driver, table.a);
    let effects = choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(
        lines(&effects),
        ["[server] C on cards [0] (placement 1 of 2, least load)"]
    );
    assert_eq!(active(&driver, table.c), Some(table.c_placements[0]), "A's card");
    assert!(
        choice::held(driver.core(), Some(table.c_placements[1])),
        "the taken card is kept: nothing is drained on it"
    );
    assert!(
        driver.core().residents.contains(&table.a),
        "A is the old the swap ends, and that is 5b's"
    );
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OutsideCards::test_a_resident_on_a_taken_card_is_not_drained
///
/// adapted: the drain is the swap's (rule S5, task 5b), so this asserts the choice that
/// decides it: with A idle on card 0 and B idle on the fuller card 1, an outside job
/// that takes card 1 keeps it, so C is placed on card 0 and B's card is never the one
/// drained.
#[test]
fn a_resident_on_a_taken_card_is_not_drained() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[read(0, THE_LESSER_MIB, &[]), read(1, THE_FULLER_MIB, &[])],
    );
    resident(&mut driver, table.a);
    resident(&mut driver, table.b);
    sample(
        &mut driver,
        &[
            read(0, THE_LESSER_MIB, &[]),
            read(1, THE_FULLER_MIB, &[(OUTSIDE_PID, 10 * 1024)]),
        ],
    );
    let effects = choice::place(driver.core_mut(), table.c, &[]);
    assert_eq!(
        lines(&effects),
        ["[server] C on cards [0] (placement 1 of 2, least load)"],
        "card 1 is the fuller and B's, but it is kept"
    );
    assert!(driver.core().residents.contains(&table.b), "B stands");
    choice::end_choice(driver.core_mut(), table.c);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OutsideCards::test_a_little_outside_use_is_ignored
///
/// Rule R1.1(b): 1 GiB on a card is under `outside_mib`, so the card stays the
/// router's, and C loads on it beside the job on the fuller card.
#[test]
fn a_little_outside_use_is_ignored() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[
            read(0, THE_FULLER_MIB, &[(7, 10 * 1024)]),
            read(1, THE_LESSER_MIB, &[(OUTSIDE_PID, 1024)]),
        ],
    );
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OutsideCards::test_the_routers_own_engine_is_not_an_outside_process
///
/// Rule R1.2: the memory of a process the router started is the router's own, so B's
/// engine on card 1 takes nothing and C loads beside it, on the card that holds it.
#[test]
fn the_routers_own_engine_is_not_an_outside_process() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[read(0, THE_FULLER_MIB, &[]), read(1, THE_LESSER_MIB, &[])],
    );
    resident(&mut driver, table.b);
    set_engine_pid(&mut driver, table.b, OUTSIDE_PID);
    sample(
        &mut driver,
        &[
            read(0, THE_FULLER_MIB, &[(7, 10 * 1024)]),
            read(1, THE_LESSER_MIB, &[(OUTSIDE_PID, 10 * 1024)]),
        ],
    );
    resident(&mut driver, table.c);
    assert_eq!(
        active(&driver, table.c),
        Some(table.c_placements[1]),
        "card 1 holds its own engine's memory, which is not an outside job's"
    );
    driver.assert_invariants();
}

/// Python: adapted: `OutsideCards::test_the_routers_own_engine_is_not_an_outside_process`
/// with the engine the router is ending rather than serving. Rule R1.2's `_own_pids`
/// reads the process of every engine it started, and the core keeps the process of an
/// engine that survived QUIT, TERM and KILL (`ReplicaState::Stuck`): its memory is the
/// router's own until the kernel takes it back.
#[test]
fn an_engine_the_router_is_ending_is_still_its_own_process() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[read(0, THE_LESSER_MIB, &[]), read(1, THE_FULLER_MIB, &[])],
    );
    resident(&mut driver, table.b);
    let engine = driver
        .core()
        .replicas
        .iter()
        .find(|(_, entry)| entry.model == table.b)
        .map(|(replica, _)| *replica)
        .expect("B has a replica");
    let generation = driver.core_mut().next_generation();
    driver.core_mut().replicas.get_mut(&engine).expect("the replica").state = ReplicaState::Stuck {
        generation,
        pid: OUTSIDE_PID,
    };
    sample(
        &mut driver,
        &[
            read(0, THE_FULLER_MIB, &[(7, 10 * 1024)]),
            read(1, THE_LESSER_MIB, &[(OUTSIDE_PID, 10 * 1024)]),
        ],
    );
    assert_eq!(
        choice::kept_from(driver.core(), 1),
        None,
        "the memory of the corpse the router is still ending is its own"
    );
    resident(&mut driver, table.c);
    assert_eq!(
        active(&driver, table.c),
        Some(table.c_placements[1]),
        "and C loads on the card it stands on, beside it"
    );
    driver.assert_invariants();
}

/// Python: adapted: rule R1.2 `_own_pids` collects the vision sidecar's pid too
/// (`serve/router.py` L277-287), and the engine reports the whole tree at spawn
/// (`flowtilla_engine::backend::Spawned`). A sidecar is only ever in that tree,
/// never in a replica's state, so the card choice must read the tree: card 1 holds
/// the sidecar's memory, which is the router's own, and C loads beside it.
#[test]
fn a_sidecar_pid_on_a_card_is_the_routers_own() {
    let (mut driver, table) = table();
    let engine = first_replica(&driver, table.b);
    let generation = driver.core_mut().next_generation();
    driver.step(Event::Spawned {
        replica: engine,
        generation,
        pids: vec![MAIN_PID, SIDECAR_PID],
    });
    sample(
        &mut driver,
        &[
            read(0, THE_FULLER_MIB, &[(OUTSIDE_PID, 10 * 1024)]),
            read(1, THE_LESSER_MIB, &[(SIDECAR_PID, 10 * 1024)]),
        ],
    );
    assert!(
        choice::kept_from(driver.core(), 0).is_some(),
        "card 0 is taken by a real outside job"
    );
    assert_eq!(
        choice::kept_from(driver.core(), 1),
        None,
        "the sidecar's memory is the router's own, not an outside job's"
    );
    resident(&mut driver, table.c);
    assert_eq!(
        active(&driver, table.c),
        Some(table.c_placements[1]),
        "C loads on the card the sidecar stands on"
    );
    driver.assert_invariants();
}

/// Python: adapted: rule R1.2 with rule R3.1 - a parked engine's process is asleep
/// but alive, so its pid tree is kept and the memory it holds on a card is still
/// the router's own. The state of a Parked replica names no pid, so only the tree
/// can say the card is the router's.
#[test]
fn a_parked_replicas_pid_is_the_routers_own() {
    let (mut driver, table) = table();
    let engine = first_replica(&driver, table.b);
    let generation = driver.core_mut().next_generation();
    driver.step(Event::Spawned {
        replica: engine,
        generation,
        pids: vec![MAIN_PID],
    });
    driver.core_mut().replicas.get_mut(&engine).expect("the replica").state = ReplicaState::Parked {
        placement: None,
        generation,
        held_mib: 2048,
    };
    sample(
        &mut driver,
        &[
            read(0, THE_FULLER_MIB, &[]),
            read(1, THE_LESSER_MIB, &[(MAIN_PID, 10 * 1024)]),
        ],
    );
    assert_eq!(
        choice::kept_from(driver.core(), 1),
        None,
        "a parked engine's process is alive, so its memory is the router's own"
    );
    driver.assert_invariants();
}

/// Python: adapted: rule R1.2 - a process the router observed gone is no longer the
/// router's, so its pid tree leaves the books when the process exits. The pid is
/// then nobody's to excuse: a card it shows on is taken (as a reused pid would be).
#[test]
fn an_exited_engine_pid_is_no_longer_the_routers_own() {
    let (mut driver, table) = table();
    let engine = first_replica(&driver, table.b);
    let generation = driver.core_mut().next_generation();
    driver.step(Event::Spawned {
        replica: engine,
        generation,
        pids: vec![MAIN_PID],
    });
    // While the engine lives, the card its pid holds is the router's own.
    sample(&mut driver, &[read(1, THE_LESSER_MIB, &[(MAIN_PID, 10 * 1024)])]);
    assert_eq!(choice::kept_from(driver.core(), 1), None);
    // The process is observed gone: the tree leaves the books (rule R1.2).
    driver.step(Event::ProcessExited {
        pid: MAIN_PID,
        generation,
    });
    sample(&mut driver, &[read(1, THE_LESSER_MIB, &[(MAIN_PID, 10 * 1024)])]);
    assert!(
        choice::kept_from(driver.core(), 1).is_some(),
        "the exited engine's pid is no longer the router's own"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OutsideCards::test_a_card_nvml_cannot_read_is_not_taken
///
/// Rule R1.2: a process whose memory NVML will not report counts as nothing, so card 1
/// is not taken and C loads on it. The reader lists the process with its amount unknown
/// (`used_mib: None`, as the Python's `outside[1] = [(999, None)]` does), and the Core
/// counts an unpriced row as no row at all.
#[test]
fn a_card_nvml_cannot_read_is_not_taken() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[
            read(0, THE_FULLER_MIB, &[(7, 10 * 1024)]),
            read_unpriced(1, THE_LESSER_MIB, &[(999, None)]),
        ],
    );
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: adapted: rule R1.2 with the reader unable to list a card's processes at
/// all (`processes: None`, `flowtilla_hw::nvml`): an unreadable list is nobody
/// holding the card, so card 1 is not taken and C loads on it beside the priced job
/// on card 0.
#[test]
fn a_card_whose_process_list_cannot_be_read_is_not_taken() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[
            read(0, THE_FULLER_MIB, &[(7, 10 * 1024)]),
            read_no_list(1, THE_LESSER_MIB),
        ],
    );
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OutsideCards::test_a_model_with_no_card_left_is_refused_at_once
///
/// Rule R1.10: G has card 1 only and card 1 is taken, so there is nowhere for it and
/// the refusal names the card, the pid and the MiB. `schedule` does not call `nowhere`
/// yet (the worker is task 5b), so the test calls it where the Python's worker does;
/// its message is the 503's body.
#[test]
fn a_model_with_no_card_left_is_refused_at_once() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[read(0, FREE_MIB, &[]), read(1, FREE_MIB, &[(OUTSIDE_PID, 10 * 1024)])],
    );
    let msg = choice::nowhere(driver.core(), table.g).expect("G's only card is taken");
    assert_eq!(
        msg,
        format!("G has no card: card 1 held by an outside process (pid {OUTSIDE_PID}, 10240 MiB)")
    );
    assert!(msg.contains("outside process") && msg.contains("4242") && msg.contains("10240"));
    assert_eq!(
        choice::nowhere(driver.core(), table.c),
        None,
        "C has card 0 left, so nothing is refused"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::OutsideCards::test_a_model_with_no_placements_loads_on_a_taken_card
///
/// Rule R1.10 (FIX-12 G): the outside reading judges placed models only, so a model
/// with no placements is never refused because of outside processes and loads beside
/// the job - on the kept card, which it is on already.
#[test]
fn a_model_with_no_placements_loads_on_a_taken_card() {
    let (mut driver, table) = table();
    sample(&mut driver, &[read(1, FREE_MIB, &[(OUTSIDE_PID, 20000)])]);
    assert!(
        choice::kept_from(driver.core(), 1).is_some(),
        "the card is kept for a model that has a choice to make"
    );
    assert_eq!(choice::nowhere(driver.core(), table.b), None);
    resident(&mut driver, table.b);
    assert!(driver.core().residents.contains(&table.b));
    driver.assert_invariants();
}

/// Python: adapted: no `OutsideCards` test puts a process at the bound exactly, so this
/// pins rule R1.1's strict `>`: exactly `outside_mib` leaves the card free.
#[test]
fn a_process_at_exactly_the_bound_leaves_the_card_free() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[
            read(0, THE_LESSER_MIB, &[]),
            read(1, THE_FULLER_MIB, &[(OUTSIDE_PID, 4096)]),
        ],
    );
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: adapted: the other side of rule R1.1's strict `>`: one MiB over the bound
/// takes the card.
#[test]
fn one_mib_over_the_bound_takes_the_card() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[
            read(0, THE_LESSER_MIB, &[]),
            read(1, THE_FULLER_MIB, &[(OUTSIDE_PID, 4097)]),
        ],
    );
    assert!(choice::kept_from(driver.core(), 1).is_some());
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[0]));
    driver.assert_invariants();
}

/// Python: adapted: the Python's `taken` puts one process on a card, so no test reads a
/// card with two. Rule R1.2 sorts the reading by memory, most first, and R1.1 judges it
/// by its first row, so the big process takes the card wherever the reader listed it.
#[test]
fn the_reading_keeps_the_most_memory_first() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[read(0, FREE_MIB, &[]), read(1, FREE_MIB, &[(7, 100), (9, 10 * 1024)])],
    );
    assert_eq!(
        driver.core().outside.get(&1),
        Some(&OutsideReading {
            at: driver.now(),
            procs: vec![(9, 10 * 1024), (7, 100)],
        })
    );
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[0]));
    driver.assert_invariants();
}

/// Python: adapted: rule R1.2 reads at most `NVML_PROCESSES_PER_CARD` rows of a card
/// (vram.py 39-43). The rows past it are not read at all, so one of them holding the
/// card takes nothing and the card stays the router's.
#[test]
fn only_the_first_rows_of_a_card_are_read() {
    let (mut driver, table) = table();
    let bound = u32::try_from(NVML_PROCESSES_PER_CARD).expect("64 fits a u32");
    let mut rows: Vec<(u32, u64)> = (0..bound).map(|row| (100 + row, 10)).collect();
    rows.push((bound, 20 * 1024));
    sample(
        &mut driver,
        &[read(0, THE_LESSER_MIB, &[]), read(1, THE_FULLER_MIB, &rows)],
    );
    assert_eq!(
        driver.core().outside.get(&1).map(|reading| reading.procs.len()),
        Some(NVML_PROCESSES_PER_CARD)
    );
    assert_eq!(
        choice::kept_from(driver.core(), 1),
        None,
        "the row past them is not read"
    );
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[1]));
    driver.assert_invariants();
}

/// Python: adapted: the Python's fake answers every card, so no test reads a machine
/// whose process list was never read. Rule R1.11: no reading is not a reason to take a
/// card, and nothing is refused on one.
#[test]
fn a_card_with_no_reading_is_not_taken() {
    let (mut driver, table) = table();
    assert_eq!(choice::kept_from(driver.core(), 0), None);
    assert_eq!(choice::kept_from(driver.core(), 1), None);
    assert!(!choice::held(driver.core(), Some(table.c_placements[0])));
    assert_eq!(choice::nowhere(driver.core(), table.g), None);
    resident(&mut driver, table.c);
    assert_eq!(active(&driver, table.c), Some(table.c_placements[0]));
    driver.assert_invariants();
}

/// Python: adapted: `CardReserve::test_a_model_pinned_to_a_reserved_card_is_refused_at_once`
/// (9a owns the reserve tests). It is here because rule R1.10's hold half is 7b's: a
/// placed model on a reserved card is refused with the hold's message.
#[test]
fn a_model_pinned_to_a_reserved_card_is_refused_at_once() {
    let (mut driver, table) = table();
    sample(
        &mut driver,
        &[read(0, THE_LESSER_MIB, &[]), read(1, THE_FULLER_MIB, &[])],
    );
    booked_hold(&mut driver, 1, "trainer");
    let msg = choice::nowhere(driver.core(), table.g).expect("G's only card is reserved");
    assert_eq!(
        msg,
        "G has no card: card 1 (trainer) reserved for work outside the router"
    );
    assert_eq!(choice::nowhere(driver.core(), table.c), None, "C has card 0 left");
    driver.assert_invariants();
}

/// Python: adapted: rule R1.11 with rule R1.10: a model whose cards are unknown is
/// refused on every card a hold names, each named once, the cards in their order.
#[test]
fn a_model_with_unknown_cards_is_refused_on_the_held_cards() {
    let (mut driver, _table) = table();
    let model = add_unknown(&mut driver, "U");
    booked_hold(&mut driver, 1, "trainer");
    booked_hold(&mut driver, 0, "bench");
    let msg = choice::nowhere(driver.core(), model).expect("its cards are unknown and both cards are held");
    assert_eq!(
        msg,
        "U has no card: card 0 (bench) reserved for work outside the router; \
         card 1 (trainer) reserved for work outside the router"
    );
    driver.assert_invariants();
}

/// Python: adapted: the `outside=False` half of rule R1.10. The Python's
/// `test_a_model_with_no_placements_loads_on_a_taken_card` says an outside process
/// never refuses a model with no placements; a hold still turns it away.
#[test]
fn a_model_with_no_placements_is_refused_on_a_reserved_card() {
    let (mut driver, table) = table();
    booked_hold(&mut driver, 1, "trainer");
    let msg = choice::nowhere(driver.core(), table.b).expect("B is pinned to the reserved card");
    assert_eq!(
        msg,
        "B has no card: card 1 (trainer) reserved for work outside the router"
    );
    driver.assert_invariants();
}

/// Python: adapted: rule R1.1(b) with both halves of the reading on the machine at
/// once: an outside process keeps card 1 and a hold keeps card 0, so `pick` has no
/// free candidate and `nowhere` names the two cards, each by its own reason.
#[test]
fn a_card_kept_by_a_process_and_one_kept_by_a_hold_are_named_apart() {
    let (mut driver, table) = table();
    booked_hold(&mut driver, 0, "trainer");
    sample(
        &mut driver,
        &[
            read(0, THE_FULLER_MIB, &[]),
            read(1, THE_FULLER_MIB, &[(OUTSIDE_PID, 10 * 1024)]),
        ],
    );
    let (placement, reason) = choice::pick(driver.core(), table.c, &[]).expect("C has placements");
    assert_eq!(reason, Reason::LeastLoad, "no card is free and both are kept");
    assert_eq!(placement, table.c_placements[0]);
    let msg = choice::nowhere(driver.core(), table.c).expect("both of C's cards are kept");
    assert_eq!(
        msg,
        "C has no card: card 0 (trainer) reserved for work outside the router; \
         card 1 held by an outside process (pid 4242, 10240 MiB)"
    );
    driver.assert_invariants();
}
