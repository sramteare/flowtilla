//! Room making (R4.6), the RAM floor (R4.7) and the periodic floor guard
//! (R4.8, R4.9) with `RamShort`'s outcome text (R4.10) - `docs/plan.md` §6,
//! task 10b.
//!
//! Ported from `basalt-ram-room` `serve/tests/test_parking.py` at Core level.
//! The translation of that fixture's machinery:
//!
//! * "the model is parked holding N" is a `Parked` replica and the cache's book
//!   (the bookkeeping of rule R3.2 is task 11a's; the rig writes both, so the
//!   invariant checker is never told a lie);
//! * "the request loads the model" is the state the swap's claim leaves behind -
//!   a `Loading` replica whose `kind` is `Weights` (S1 step 3) - because the room
//!   decision runs *before* the engine start effect goes out (S1 step 7).
//!   `ram::make_room` is called directly here: wiring it into the swap is the
//!   integration's task, not this one;
//! * `mock.patch("serve.router.available_ram_mib", ...)` is the `available_mib`
//!   argument: the figure the loop re-reads after an evict, which the Python fakes
//!   by counting the `evict` events it has already seen;
//! * "the parked model was ended" is the `Effect::StartOp` of kind `Evict`, and
//!   "the engine never started" is the absence of any refusal: this task emits no
//!   engine start at all (the swap emits it on `Room::Go`), so a test that expects
//!   no start asserts that no effect names a replica at all;
//! * `self.router.guard_once()` is [`ram::guard_once`] and the guard's beat is the
//!   core's [`Event::Tick`] (`ram::on_tick`, rule R4.8).
//!
//! What the Python reads back from `/v1/models` rows or from a `parked()` list of
//! cache keys - the books an ended parked model leaves are task 11a's - is read
//! here on the evict effects, which is what this task decides.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::items_after_test_module,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use flowtilla_hw::hardware::Snapshot;
use flowtilla_router::bounds::GUARD_BEAT_S;
use flowtilla_router::core::state::{Config, Model, Placement, RamSizing, Replica};
use flowtilla_router::core::types::{
    Effect, Event, Load, LoadKind, ModelId, Need, Op, OpId, OpKind, OpResult, Outcome, PlacementId, RamNeedKey,
    ReplicaId, ReplicaState, TurnId, TurnState,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::{park, ram, ram_store};

/// `Parking::setUp`'s `HELD` (`serve/tests/test_parking.py` L112-116): what an
/// engine holds parked when the swap parks it, and what the rig's `chat` answers a
/// park with.
const HELD: u64 = 3_000;

// ----------------------------------------------------------------- rig ----

/// The `Parking` fixture: one engine per model, a model cache and a RAM floor, plus
/// two placements for the model that needs them (R4.1's per-placement needs are
/// exactly what the room is made for).
struct Rig {
    driver: Driver,
    by_name: BTreeMap<&'static str, (ModelId, ReplicaId)>,
    name_of: BTreeMap<ReplicaId, &'static str>,
    /// Every effect `make_room`, the guard and the driver emitted, in order: the
    /// Python's `self.events` and `self.out` in one place.
    seen: Vec<Effect>,
    /// How many readings this rig has handed the core, so every one carries a stamp
    /// of its own (R4.6 step 4 re-reads after every evict, and the room check
    /// decides again only on a reading of its own).
    readings: u64,
    /// What an engine holds parked when the swap parks it: the fixture's `HELD`,
    /// which a test that ends parked models to make room raises, as the Python's
    /// does (`self.HELD = {**self.HELD, "A": 30_000, ..}`).
    held: u64,
}

impl Rig {
    /// `Parking::setUp` with the given cache budget (0 is off, as `Router` with no
    /// cache) and RAM floor.
    fn new(cache_mib: u64, floor_mib: u64, names: &[&'static str]) -> Self {
        let mut rig = Self {
            driver: Driver::new(Config {
                cache_mib,
                ram_floor_mib: floor_mib,
                ..Config::default()
            }),
            by_name: BTreeMap::new(),
            name_of: BTreeMap::new(),
            seen: Vec::new(),
            readings: 0,
            held: HELD,
        };
        for name in names {
            rig.add_model(name);
        }
        rig
    }

    /// A cold engine of `model`, named after its model.
    fn cold(&mut self, model: ModelId, name: &'static str) -> ReplicaId {
        let core = self.driver.core_mut();
        let replica = core.next_replica();
        core.replicas.insert(
            replica,
            Replica {
                model,
                state: ReplicaState::Cold,
                ram_need: Need::Unmeasured,
                size_bytes: None,
                cards: None,
            },
        );
        self.name_of.insert(replica, name);
        replica
    }

    fn add_model(&mut self, name: &'static str) -> (ModelId, ReplicaId) {
        let model = self.driver.core_mut().next_model();
        let replica = self.cold(model, name);
        self.driver
            .core_mut()
            .models
            .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
        self.by_name.insert(name, (model, replica));
        (model, replica)
    }

    /// A second engine on `name`, which makes the model a pool: its replicas load
    /// as one model and their needs add up (R4.6's `replicas_for`).
    fn add_replica(&mut self, name: &'static str) -> ReplicaId {
        let (model, _) = self.id(name);
        let replica = self.cold(model, name);
        let core = self.driver.core_mut();
        let entry = core.models.get_mut(&model).expect("the model");
        entry.replicas.push(replica);
        entry.pool = true;
        replica
    }

    /// Two placements on one card each, the first one active (R1.7's written order).
    fn add_placements(&mut self, name: &'static str, cards: &[u32]) -> Vec<PlacementId> {
        let (model, _) = self.id(name);
        let core = self.driver.core_mut();
        let ids: Vec<PlacementId> = cards.iter().map(|_| core.next_placement()).collect();
        for (id, card) in ids.iter().zip(cards) {
            core.placements.insert(
                *id,
                Placement {
                    group: 0,
                    cards: Some(BTreeSet::from([*card])),
                    gpu_mode: None,
                },
            );
        }
        let entry = core.models.get_mut(&model).expect("the model");
        entry.placements.clone_from(&ids);
        entry.active = ids.first().copied();
        ids
    }

    /// Stand a placed replica on one of its placements, as `_place` and `use` do.
    fn use_placement(&mut self, name: &'static str, placement: PlacementId) {
        let (model, replica) = self.id(name);
        let state = {
            let core = self.driver.core_mut();
            core.models.get_mut(&model).expect("the model").active = Some(placement);
            core.replicas.get_mut(&replica).expect("the replica").state.clone()
        };
        if let ReplicaState::Loading {
            op,
            generation,
            pid,
            kind,
            ..
        } = state
        {
            self.driver
                .core_mut()
                .replicas
                .get_mut(&replica)
                .expect("the replica")
                .state = ReplicaState::Loading {
                op,
                placement: Some(placement),
                generation,
                pid,
                kind,
            };
        }
    }

    fn id(&self, name: &'static str) -> (ModelId, ReplicaId) {
        self.by_name[name]
    }

    fn replica(&self, name: &'static str) -> ReplicaId {
        self.id(name).1
    }

    /// `self.chat(name)`'s end state: the model is loaded (T12).
    fn resident(&mut self, name: &'static str) {
        let (model, replica) = self.id(name);
        let core = self.driver.core_mut();
        let generation = core.next_generation();
        core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Resident {
            placement: None,
            generation,
            pid: Some(400 + u32::try_from(replica.0).expect("a small id")),
            draining: None,
            drain_deadline: None,
        };
        if !core.residents.contains(&model) {
            core.residents.push(model);
            core.current = Some(model);
        }
    }

    /// Its engine died and nothing has restarted it (the state `ProcessExited`
    /// leaves, F2): the model is no longer a resident.
    fn engine_died(&mut self, name: &'static str) {
        let (model, replica) = self.id(name);
        let core = self.driver.core_mut();
        core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Cold;
        core.residents.retain(|resident| *resident != model);
        if core.current == Some(model) {
            core.current = core.residents.last().copied();
        }
    }

    /// `self.router._park(svc)`: in the cache, holding `held_mib`, most recently
    /// used (R3.1, R3.2).
    fn park(&mut self, name: &'static str, held_mib: u64) {
        let (_model, replica) = self.id(name);
        self.park_replica(replica, held_mib);
    }

    fn park_replica(&mut self, replica: ReplicaId, held_mib: u64) {
        let core = self.driver.core_mut();
        let generation = core.next_generation();
        core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Parked {
            placement: None,
            generation,
            held_mib,
        };
        core.cache.add(replica, held_mib);
    }

    /// A swap taking a parked replica out of the cache to wake it (S1 step 2):
    /// the op the swap opens is a `Load` under `LoadKind::Wake` - there is no
    /// `OpKind::Wake` (task A9) - and the figure it held is then lost to the
    /// core, which is why `make_room` is *given* the credit (R4.6 step 3).
    fn wake_claim(&mut self, name: &'static str) -> OpId {
        self.claim_replica(self.replica(name), LoadKind::Wake)
    }

    /// The state the swap's claim leaves behind for a weights load (S1 step 3,
    /// `LoadKind::Weights`): what `make_room` reads at S1 step 7, before the start
    /// effect goes out.
    fn claim_weights(&mut self, name: &'static str) -> OpId {
        let replica = self.replica(name);
        self.claim_replica(replica, LoadKind::Weights)
    }

    fn claim_replica(&mut self, replica: ReplicaId, kind: LoadKind) -> OpId {
        let now = self.driver.now();
        let core = self.driver.core_mut();
        // The engine this replica had before: its op is gone, as the report that
        // ended it would have taken it.
        if let Some(old) = crate_op_of(&core.replicas.get(&replica).expect("the replica").state) {
            core.ops.remove(&old);
        }
        // S1 step 2: a swap takes every replica of its target that is parked out of
        // the cache before it loads it, which is what the core's own `open_op` does
        // and what keeps the books honest (R3.1: a book names a `Parked` replica).
        if matches!(
            core.replicas.get(&replica).expect("the replica").state,
            ReplicaState::Parked { .. }
        ) {
            core.cache.take(&replica);
        }
        let op = core.next_op();
        let generation = core.next_generation();
        // Both claims are the swap's `Load` (a wake is a `Load` under
        // `LoadKind::Wake`, a weights load under `LoadKind::Weights`); the kind
        // lives on the state the claim moves the replica to (S1 step 3).
        core.ops.insert(
            op,
            Op {
                target: replica,
                kind: OpKind::Load,
                deadline: now + Duration::from_secs(3600),
            },
        );
        core.replicas.get_mut(&replica).expect("the replica").state = ReplicaState::Loading {
            op,
            placement: None,
            generation,
            pid: None,
            kind,
        };
        op
    }

    /// The load's measurement (R4.3): the need on the placement it loaded on (R4.1).
    fn measured(&mut self, name: &'static str, need_mib: u64) {
        let replica = self.replica(name);
        self.measured_on(replica, need_mib);
    }

    /// Mark `name`'s engine as one that sizes its RAM to what is free (P6.13).
    fn sizes_ram_to_free(&mut self, name: &'static str) {
        let model = self.model(name);
        if let Some(entry) = self.driver.core_mut().models.get_mut(&model) {
            entry.ram_sizing = RamSizing::ToFree;
        }
    }

    fn measured_on(&mut self, replica: ReplicaId, need_mib: u64) {
        ram::on_load_measured(self.driver.core_mut(), replica, Some(need_mib));
    }

    /// The need a previous start left in the ledger under this key (R4.4).
    fn saved(&mut self, key: &RamNeedKey, need_mib: u64) {
        self.driver.core_mut().ram_needs.ledger.insert(key.clone(), need_mib);
    }

    /// A reading of the machine, through the core's own door (R4.6 step 4). Every
    /// reading carries a stamp of its own - the driver's clock plus the count of
    /// the readings this rig has taken, a millisecond each - because the Python's
    /// `available_ram_mib` is a fresh call after every evict and the room check
    /// decides again only on a reading of its own: a check that ran on the reading
    /// it had already decided on would end a second parked copy on a figure the
    /// first evict has moved.
    fn reading(&mut self, available_mib: Option<u64>) {
        self.readings += 1;
        let snapshot = Snapshot {
            taken_at: self.driver.now() + Duration::from_millis(self.readings),
            cards: Vec::new(),
            available_ram_mib: available_mib,
        };
        let effects = self.driver.step(Event::Hw(snapshot));
        self.seen.extend(effects);
    }

    // ------------------------------------------- the swap's own drive (S1) ----

    fn model(&self, name: &'static str) -> ModelId {
        self.id(name).0
    }

    /// `self.chat(name)`: a request for `name`, which loads it and is then released
    /// by the engine, so the next request can open a swap (T13 step 7). With no
    /// reading in the core the room check proceeds (R4.9), so this is the fixture's
    /// `chat` up to the engines.
    fn chat(&mut self, name: &'static str) {
        let turn = self.driver.join(self.model(name));
        self.settle();
        self.release(turn);
        self.driver.assert_invariants();
    }

    /// Carry every op the core is still waiting on to its answer: a park sleeps
    /// holding what the fixture says it holds, an ending ends, a load loads and
    /// measures nothing (R4.3's `None`). The Python's `chat` waits for the request;
    /// this waits for the engines.
    fn settle(&mut self) {
        for _ in 0..12 {
            let Some((op, kind)) = self.pending() else {
                return;
            };
            let result = match kind {
                OpKind::Park => Ok(OpResult::Parked { held_mib: self.held }),
                OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
                OpKind::Unload | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => Ok(OpResult::Done),
            };
            let effects = self.driver.complete_op(op, result);
            self.seen.extend(effects);
            self.driver.assert_invariants();
        }
        panic!("the swap did not settle");
    }

    /// The first op the core is still waiting on, and its kind.
    fn pending(&self) -> Option<(OpId, OpKind)> {
        self.driver
            .core()
            .ops
            .iter()
            .map(|(op, record)| (*op, record.kind))
            .next()
    }

    /// The engine released the request (rule T11).
    fn release(&mut self, turn: TurnId) {
        let lease = match &self.driver.core().turns.get(&turn).expect("the turn").state {
            TurnState::Running { replica, generation } => Some((*replica, *generation)),
            TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => None,
        };
        let Some((replica, generation)) = lease else {
            return;
        };
        let effects = self.driver.step(Event::RequestEnded {
            turn,
            replica,
            generation,
            summary: None,
        });
        self.seen.extend(effects);
    }

    /// The engine operations every effect asked for, as `(name, kind)` pairs, in
    /// order (the Python's `self.events`).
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

    /// `Router._make_room(svc)`: the decision for `name`'s load on this reading,
    /// crediting `credit_mib` (R4.6 step 3's `_waking`).
    fn make_room(
        &mut self,
        name: &'static str,
        keys: &[(ReplicaId, RamNeedKey)],
        credit_mib: u64,
        available_mib: Option<u64>,
    ) -> ram::Room {
        let (model, _) = self.id(name);
        let now = self.driver.now();
        let (room, effects) = ram::make_room(self.driver.core_mut(), model, keys, credit_mib, available_mib, now);
        self.seen.extend(effects);
        self.driver.assert_invariants();
        room
    }

    /// `Router.guard_once()`.
    fn guard_once(&mut self, available_mib: Option<u64>) -> Vec<Effect> {
        let now = self.driver.now();
        let effects = ram::guard_once(self.driver.core_mut(), available_mib, now);
        self.seen.extend(effects.iter().cloned());
        self.driver.assert_invariants();
        effects
    }

    /// Jump the clock and record the `Tick`s it fires, the way [`Rig::beat`]
    /// records its own: the guard's beat is a deadline like any other.
    fn advance(&mut self, by: Duration) -> Vec<Effect> {
        let effects = self.driver.advance(by);
        self.seen.extend(effects.iter().cloned());
        effects
    }

    /// The guard's beat: a `Tick` (R4.8).
    fn beat(&mut self) -> Vec<Effect> {
        let effects = self.driver.step(Event::Tick);
        self.seen.extend(effects.iter().cloned());
        effects
    }

    fn state_of(&self, replica: ReplicaId) -> ReplicaState {
        self.driver.core().replicas[&replica].state.clone()
    }

    /// The models an `Evict` start op named, in the order the effects came (the
    /// Python's `[e for e in self.events if e[0] == "evict"]`).
    fn evicted(&self) -> Vec<&'static str> {
        self.seen
            .iter()
            .filter_map(|effect| match effect {
                Effect::StartOp { replica, kind, .. } if *kind == OpKind::Evict => Some(self.name_of[replica]),
                Effect::Reply(_)
                | Effect::StartOp { .. }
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

    /// Every effect that asks for an engine operation, of any kind (the Python's
    /// `start`, `end` and `evict` events together).
    fn engine_ops(&self) -> usize {
        self.seen
            .iter()
            .filter(|effect| matches!(effect, Effect::StartOp { .. }))
            .count()
    }

    /// The `Log` lines, joined (the Python's `self.out.getvalue()`).
    fn log(&self) -> String {
        self.seen
            .iter()
            .filter_map(|effect| match effect {
                Effect::Log { line } => Some(format!("{line}\n")),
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

    /// The parked models, least recently used first (the Python's `parked()`). An
    /// evicted one leaves the books when its ending is *booked*, not when its op
    /// answers: R3.4's `_evict` takes the book first and only then ends the engine
    /// (`serve/router.py` L1572-1580), so a copy whose ending is under way is not
    /// parked any more and no other loop names it.
    fn parked(&self) -> Vec<&'static str> {
        let books = self.driver.core().cache.keys();
        books.into_iter().map(|r| self.name_of[r]).collect()
    }

    /// `Parking::setUp`'s `HELD`, raised: what every park from here on answers with.
    fn hold(&mut self, held_mib: u64) {
        self.held = held_mib;
    }

    /// The next op of `kind` the core is waiting on answered: an ending ends, a park
    /// sleeps holding what the fixture says it holds, a load loads. The Python's
    /// `chat` waits for the request; this is one engine's answer, which is what a
    /// room-making swap needs in between its readings.
    fn answer_kind(&mut self, kind: OpKind) -> Vec<Effect> {
        let op = self
            .driver
            .core()
            .ops
            .iter()
            .find(|(_, record)| record.kind == kind)
            .map(|(op, _)| *op)
            .expect("the op is running");
        let result = match kind {
            OpKind::Park => Ok(OpResult::Parked { held_mib: self.held }),
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Unload | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => Ok(OpResult::Done),
        };
        let effects = self.driver.complete_op(op, result);
        self.seen.extend(effects.iter().cloned());
        self.driver.assert_invariants();
        effects
    }

    /// The ending of `name`'s parked copy answered (rule R3.4): its book leaves the
    /// cache and the copy is out of it, so the next look at the books names the one
    /// after it.
    fn answer(&mut self, name: &'static str) {
        let replica = self.replica(name);
        let op = self
            .driver
            .core()
            .ops
            .iter()
            .find(|(_, record)| record.target == replica && record.kind == OpKind::Evict)
            .map(|(op, _)| *op)
            .expect("the ending is running");
        let effects = self.driver.complete_op(op, Ok(OpResult::Done));
        self.seen.extend(effects);
        self.driver.assert_invariants();
    }
}

/// The op a state carries, so the rig can drop it when it claims another one.
fn crate_op_of(state: &ReplicaState) -> Option<OpId> {
    match state {
        ReplicaState::Loading { op, .. }
        | ReplicaState::Waking { op, .. }
        | ReplicaState::Parking { op, .. }
        | ReplicaState::Sleeping { op, .. }
        | ReplicaState::Unloading { op, .. } => Some(*op),
        ReplicaState::Cold
        | ReplicaState::Resident { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. } => None,
    }
}

/// A ledger key as the actor builds it for a load's pack (R4.4).
fn ledger_key(pack: &str, size_bytes: u64, cards: &[u32], flags: &[&str]) -> RamNeedKey {
    let words: Vec<String> = flags.iter().map(|flag| (*flag).to_string()).collect();
    let cards = cards.iter().copied().collect::<BTreeSet<u32>>();
    ram_store::ledger_key(pack, size_bytes, &cards, &words)
}

// ---------------------------------------------------- making room (R4.6) ----

/// Python: `tests/test_parking.py::MakeRoom::test_a_load_ends_parked_models_least_recently_first_to_make_room`
/// through the swap (task M-C3 item 1): the request for D opens the swap, the old C
/// is parked (S7), and S1 step 7's room check ends the parked models least recently
/// used first until the RAM fits. Every ending is answered and the reading its
/// `ReadRam` asked for is brought back, which is the Python's `available()` counting
/// the evicts it has seen; the ending itself and the book of an ended parked model
/// are task 11a's `park::on_op_done`, so "C stays parked" is read on the books.
#[test]
fn a_load_ends_parked_models_least_recently_first_to_make_room() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "C", "D"]);
    // The fixture's `HELD`, raised where ending them can make room: what they hold
    // counts (R4.6 step 4's `held`).
    rig.hold(30_000);
    for name in ["A", "B", "C"] {
        rig.chat(name);
    }
    rig.measured("D", 60_000);
    rig.reading(Some(40_000));

    // The request for D: the swap opens, the old C is parked and answers, and step 7
    // ends the least recently used parked model.
    let mark = rig.driver.mark();
    let turn = rig.driver.join(rig.model("D"));
    rig.answer_kind(OpKind::Park);
    assert_eq!(rig.evicted(), vec!["A"], "least recently used first");
    assert!(
        rig.log()
            .contains("parked A ended to make room for D (needs 60000 MiB, 40000 MiB available)"),
        "{}",
        rig.log()
    );

    // Ending A freed its RAM, and more: still short on the reading that came back,
    // so B goes next. A's ending answers first, which is the order the Python's loop
    // is in - it re-reads only after its `_evict` returned (`serve/router.py`
    // L1112-1125) - and a reading that landed before the answer would be the
    // pre-evict figure.
    rig.answer_kind(OpKind::Evict);
    rig.reading(Some(55_000));
    assert_eq!(rig.evicted(), vec!["A", "B"]);
    assert!(
        rig.log()
            .contains("parked B ended to make room for D (needs 60000 MiB, 55000 MiB available)"),
        "{}",
        rig.log()
    );

    // A and B freed enough: the loop stops and C is left alone, and D loads on the
    // reading that says so. B's ending answers before that reading, as A's did: the
    // loop reads only after the ending it booked answered.
    rig.answer("B");
    rig.reading(Some(70_000));
    rig.answer_kind(OpKind::Load);
    rig.release(turn);

    assert_eq!(
        rig.evicted(),
        vec!["A", "B"],
        "least recently first, and only as many as needed"
    );
    assert_eq!(rig.parked(), vec!["C"], "C stays parked");
    assert_eq!(
        started(rig.driver.effects_since(mark))
            .iter()
            .filter(|(_, kind)| matches!(kind, OpKind::Evict | OpKind::Load))
            .map(|(replica, _)| rig.name_of[replica])
            .collect::<Vec<_>>(),
        vec!["A", "B", "D"],
        "both endings before the load that made them"
    );
    // Every evict is followed by the re-read the loop decides on (R4.6 step 4).
    let reads = rig.seen.iter().filter(|effect| **effect == Effect::ReadRam).count();
    assert!(
        reads >= 2,
        "the loop re-reads the RAM after every evict: {}",
        rig.seen.len()
    );
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_load_stops_ending_parked_models_once_the_ram_fits`
/// through the swap (task M-C3 item 1): only as many parked models end as the need
/// takes, and the load starts on the reading that says it fits.
#[test]
fn a_load_stops_ending_parked_models_once_the_ram_fits() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "C", "D"]);
    rig.hold(30_000);
    for name in ["A", "B", "C"] {
        rig.chat(name);
    }
    rig.measured("D", 60_000);
    rig.reading(Some(40_000));

    let turn = rig.driver.join(rig.model("D"));
    rig.answer_kind(OpKind::Park);
    assert_eq!(rig.evicted(), vec!["A"], "the least recently used goes");
    // Ending A freed all of its 30000: the need fits above the floor, so nothing
    // else ends and D loads.
    rig.reading(Some(70_000));
    rig.answer_kind(OpKind::Load);
    rig.answer("A");
    rig.release(turn);

    assert_eq!(rig.evicted(), vec!["A"], "only as many as needed");
    assert_eq!(rig.parked(), vec!["B", "C"], "B and C stay parked");
    assert!(
        rig.log()
            .contains("parked A ended to make room for D (needs 60000 MiB, 40000 MiB available)"),
        "{}",
        rig.log()
    );
}

/// Python: adapted: rule R4.6 step 4's loop re-reads only after its evict answered -
/// `_make_room`'s `while True` reads `available_ram_mib()` at the top of the turn and
/// ends the victim at the bottom (`serve/router.py` L1112-1125) - so a reading that
/// lands while the engine is ending is a pre-evict figure: the RAM the ending frees is
/// not in it. A check that ran on one ends a second parked copy the first would have
/// freed, or refuses the load on a figure the evict has moved (R4.10's `RamShort`).
#[test]
fn a_reading_that_lands_before_the_evict_answers_decides_nothing() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "D"]);
    rig.hold(30_000);
    for name in ["A", "B"] {
        rig.chat(name);
    }
    rig.measured("D", 60_000);
    rig.reading(Some(40_000));

    // The request for D: the swap opens, the old B is parked and answers, and step 7
    // ends the least recently used parked model, A.
    let turn = rig.driver.join(rig.model("D"));
    rig.answer_kind(OpKind::Park);
    assert_eq!(rig.evicted(), vec!["A"], "the least recently used goes");

    // A's engine is still ending and a reading lands before its answer. It is the
    // pre-evict figure, so the loop decides on nothing and B is not ended for it.
    rig.reading(Some(41_000));
    assert_eq!(rig.evicted(), vec!["A"], "a pre-evict reading ends no second copy");

    // A's ending answers and the reading its `ReadRam` asked for comes back: 70000
    // over the 60000 the load needs is above the floor, so the loop stops, D loads and
    // B stays parked.
    rig.answer("A");
    rig.reading(Some(70_000));
    rig.answer_kind(OpKind::Load);
    rig.release(turn);

    assert_eq!(rig.evicted(), vec!["A"], "only as many as needed");
    assert_eq!(rig.parked(), vec!["B"], "B stays parked");
}

/// Python: adapted: rule R4.6 step 4's loop re-reads after its evict answered, and
/// the Rust hold waits for that reading - but every wait is bounded (`docs/design.md`
/// §3.1, M6), and a reading the actor loses never arrives: its `MACHINE_READ_WAIT`
/// overruns or the read task dies (`actor/core_task.rs`), and neither reports to the
/// core. So the hold's wait is bounded: when the reading has not arrived within the
/// bound the hold asks for it again, a bounded number of times, and then decides on
/// the last figure it has - the pre-retry behaviour, which R4.9 lets a check that
/// cannot read the machine take - and logs that it did, instead of holding the load
/// for ever.
///
/// The figures here are the refusal ones: D needs 70000, the last figure the core
/// holds is 40000 with B still parked holding 30000 - under the floor once A's book
/// is gone - so "decided on the last figure" is a `RamShort` refusal. A figure that
/// fits would load instead; what both share is that the hold ends instead of waiting.
#[test]
fn a_room_hold_whose_reading_never_comes_is_bounded() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "D"]);
    rig.hold(30_000);
    for name in ["A", "B"] {
        rig.chat(name);
    }
    rig.measured("D", 70_000);
    rig.reading(Some(40_000));

    // The request for D: the swap opens, the old B is parked and answers, and step 7
    // ends the least recently used parked model, A.
    let turn = rig.driver.join(rig.model("D"));
    rig.answer_kind(OpKind::Park);
    assert_eq!(rig.evicted(), vec!["A"], "the least recently used goes");

    // A's ending answers and the hold asks for the reading to decide on. The reading
    // never comes - the rig hands no more - so the wait is what is under test.
    rig.answer("A");
    assert!(
        rig.driver.core().room.is_some(),
        "the hold stands on the reading it asked for"
    );

    // Well past every bound the hold can arm (`ROOM_READ_WAIT` per ask plus the
    // retries, and the guard's beat on top): the clock walks, the reading never
    // comes, and the hold's asks run out.
    let mark = rig.driver.mark();
    let effects = rig.advance(Duration::from_secs(60));

    // The hold asked for the reading again after the bound ran out, instead of
    // waiting on it for ever ...
    let reads = effects.iter().filter(|effect| **effect == Effect::ReadRam).count();
    assert!(
        reads >= 1,
        "the reading is asked for again after the bound: {effects:?}"
    );
    // ... said so when the asks ran out, ...
    assert!(
        rig.log().contains("decides on the last figure it has"),
        "the give-up is logged: {}",
        rig.log()
    );
    // ... and the load was decided on the last figure: refused with `RamShort`
    // (40000 plus B's 30000 cannot carry 70000 above the floor), never held.
    let failures = failed(rig.driver.effects_since(mark));
    assert_eq!(
        failures
            .iter()
            .map(|(at, error)| (*at, error.to_string()))
            .collect::<Vec<_>>(),
        vec![(
            turn,
            "D did not load: D needs 70000 MiB of RAM, 40000 MiB available (floor 3072 MiB): not loaded".to_string()
        )],
        "the load is answered on the figure it has"
    );
    assert!(
        rig.driver.core().room.is_none(),
        "the hold is gone: the load was decided, never held for ever"
    );
    assert_eq!(rig.evicted(), vec!["A"], "the give-up ended nothing more");
    rig.driver.assert_invariants();
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_load_with_enough_ram_ends_nothing_parked`
#[test]
fn a_load_with_enough_ram_ends_nothing_parked() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "C", "D"]);
    for name in ["A", "B", "C"] {
        rig.resident(name);
        rig.park(name, 3_000);
    }
    rig.claim_weights("D");
    rig.measured("D", 60_000);

    assert_eq!(rig.make_room("D", &[], 0, Some(100_000)), ram::Room::Go);
    assert_eq!(rig.engine_ops(), 0, "{}", rig.log());
    assert_eq!(rig.parked(), vec!["A", "B", "C"]);
    assert!(rig.seen.is_empty(), "a load that fits emits nothing: {:?}", rig.seen);
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_load_with_no_measured_need_ends_nothing_parked`
#[test]
fn a_load_with_no_measured_need_ends_nothing_parked() {
    let mut rig = Rig::new(10_000, 3072, &["A", "B", "C", "D"]);
    for name in ["A", "B", "C"] {
        rig.resident(name);
        rig.park(name, 3_000);
    }
    // D is loading and nothing has measured it: no known need, so nothing is
    // refused and nothing is ended (R4.6 step 2).
    rig.claim_weights("D");

    assert_eq!(rig.make_room("D", &[], 0, Some(40_000)), ram::Room::Go);
    assert_eq!(rig.engine_ops(), 0, "{}", rig.log());
    assert_eq!(rig.parked(), vec!["A", "B", "C"]);
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_wake_ends_no_parked_model_and_remeasures_nothing`
/// adapted: a wake is not a weights load (R4.2), so with a need bigger than the RAM
/// at hand and every reason to refuse, the wake is let through and its need is left
/// exactly as it was.
#[test]
fn a_wake_ends_no_parked_model_and_remeasures_nothing() {
    let mut rig = Rig::new(10_000, 3072, &["A", "B", "C", "D"]);
    rig.resident("D");
    rig.measured("D", 60_000);
    for name in ["A", "B", "C"] {
        rig.resident(name);
        rig.park(name, 3_000);
    }
    // D is swapped back to: its parked copy wakes, holding more RAM than the need it
    // measured - a wake neither raises the need nor ends anything.
    rig.wake_claim("D");

    assert_eq!(rig.make_room("D", &[], 3_000, Some(40_000)), ram::Room::Go);
    assert_eq!(rig.engine_ops(), 0, "{}", rig.log());
    assert_eq!(ram::measured_need(rig.driver.core(), rig.replica("D")), Some(60_000));
    assert_eq!(rig.parked(), vec!["A", "B", "C"]);
    assert!(matches!(
        rig.state_of(rig.replica("D")),
        ReplicaState::Loading {
            kind: LoadKind::Wake,
            ..
        }
    ));
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_parked_model_survives_a_swap_whose_old_model_ends_and_frees_its_ram`
/// adapted: the swap ending its old model is task 5b's, and the RAM it frees shows
/// up in the reading taken after it - which is what the Python's `available()`
/// counts with `("end", "B") in self.events`.
#[test]
fn a_parked_model_survives_a_swap_whose_old_model_ends_and_frees_its_ram() {
    let mut rig = Rig::new(10_000, 3072, &["A", "B", "D"]);
    rig.resident("A");
    rig.park("A", 3_000);
    rig.resident("B");
    rig.measured("B", 60_000);
    rig.claim_weights("D");
    rig.measured("D", 50_000);

    // The swap's old model has not ended yet: its 60000 MiB are still held, and
    // ending A could never fit 50000 - so the load is refused having ended nothing,
    // and A survives.
    assert!(
        matches!(rig.make_room("D", &[], 0, Some(20_000)), ram::Room::Refuse { .. }),
        "the RAM the swap's old model still holds is not room"
    );
    assert_eq!(
        rig.evicted(),
        Vec::<&'static str>::new(),
        "nothing was ended: A survives the swap"
    );

    // Its engine ended, and the same decision on the fresh reading loads D.
    rig.engine_died("B");
    assert_eq!(rig.make_room("D", &[], 0, Some(80_000)), ram::Room::Go);
    assert_eq!(
        rig.evicted(),
        Vec::<&'static str>::new(),
        "nothing was ended: {}",
        rig.log()
    );
    assert_eq!(rig.parked(), vec!["A"]);
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_placed_model_makes_room_for_the_need_of_the_placement_it_loads_on`
/// adapted: the room half of that test - its need bookkeeping is ported in
/// `ram_needs.rs` - because the room is made for the need of the placement that
/// loads, not for the most the model ever needed on another one.
#[test]
fn a_placed_model_makes_room_for_the_need_of_the_placement_it_loads_on() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "C", "D"]);
    for name in ["A", "B", "C"] {
        rig.resident(name);
        rig.park(name, 30_000);
    }
    let placements = rig.add_placements("D", &[0, 1]);
    // D loads on its first placement and measures it, then on the second one.
    rig.claim_weights("D");
    rig.measured("D", 3_000);
    rig.use_placement("D", placements[1]);
    rig.measured("D", 40_000);

    // On the first placement 3000 fits in 8000: nothing ends.
    rig.use_placement("D", placements[0]);
    rig.claim_weights("D");
    assert_eq!(rig.make_room("D", &[], 0, Some(8_000)), ram::Room::Go);
    assert_eq!(
        rig.evicted(),
        Vec::<&'static str>::new(),
        "nothing was ended: {}",
        rig.log()
    );

    // On the second placement 40000 does not fit: the least used ends.
    rig.use_placement("D", placements[1]);
    rig.claim_weights("D");
    assert!(matches!(
        rig.make_room("D", &[], 0, Some(8_000)),
        ram::Room::Evict { .. }
    ));
    assert_eq!(rig.make_room("D", &[], 0, Some(48_000)), ram::Room::Go);
    assert!(
        rig.log()
            .contains("parked A ended to make room for D (needs 40000 MiB, 8000 MiB available)"),
        "{}",
        rig.log()
    );
    assert_eq!(rig.evicted(), vec!["A"]);
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_load_that_cannot_fit_is_refused_before_any_parked_model_is_ended`
/// through the swap (task M-C3 item 1): the refusal is F1's transaction - the head's
/// batch is failed once with F2's text and the model carries the raw failure (F3) -
/// and nothing at all was ended or started before it. The 503 body and its
/// `Retry-After` are the API's (R4.10).
#[test]
fn a_load_that_cannot_fit_is_refused_before_any_parked_model_is_ended() {
    let mut rig = Rig::new(10_000, 3072, &["A", "D"]);
    rig.chat("A");
    rig.measured("D", 60_000);
    rig.reading(Some(40_000));

    let mark = rig.driver.mark();
    let turn = rig.driver.join(rig.model("D"));
    // The swap opens, A is parked (S7) and answers; step 7 then refuses.
    rig.answer_kind(OpKind::Park);
    let since = rig.driver.effects_since(mark);

    // Ending A's 3000 could never have fitted 60000: it was not ended, and D's
    // engine never started.
    let started = started(since);
    assert!(
        !started
            .iter()
            .any(|(_, kind)| matches!(kind, OpKind::Evict | OpKind::Load)),
        "nothing was ended or started: {started:?}"
    );
    let failures = failed(since);
    assert_eq!(
        failures
            .iter()
            .map(|(at, error)| (*at, error.to_string()))
            .collect::<Vec<_>>(),
        vec![(
            turn,
            "D did not load: D needs 60000 MiB of RAM, 40000 MiB available (floor 3072 MiB): not loaded".to_string()
        )],
        "F1 fails the head's batch once, with F2's text"
    );
    // R4.10: the refusal keeps its type through F2 - the Python's `RamShort` is a
    // `GpuBusy`, so `load_failure` rebuilds it with `type(e)(text)` - which is what
    // lets the API answer the 503 with `Retry-After` instead of `EngineDied`.
    assert!(
        matches!(failures.first().map(|(_, error)| error), Some(Outcome::RamShort { .. })),
        "the refusal keeps its type: {failures:?}"
    );
    assert!(
        rig.driver.core().errors.contains_key(&rig.model("D")),
        "F3: the model carries the failure"
    );
    let core = rig.driver.core();
    let d = rig.model("D");
    assert!(
        !core
            .queue
            .iter()
            .any(|queued| core.turns.get(queued).is_some_and(|entry| entry.model == d)),
        "the queue moves on: the head's batch is over"
    );

    // The worker lives: a later request on a machine with room loads.
    rig.reading(Some(100_000));
    rig.chat("D");
    assert!(
        rig.events()
            .iter()
            .any(|(name, kind)| *name == "D" && *kind == OpKind::Load),
        "the next request loads: {:?}",
        rig.events()
    );
}

/// Python: adapted: `MakeRoom::test_a_load_that_cannot_fit_is_refused_before_any_parked_model_is_ended`
/// and rule R4.6 step 5's other half: the evicting can start and still run short on
/// the re-read, and the refusal then names the last reading, not the first.
#[test]
fn a_refusal_after_a_partial_evict_names_the_reading_that_fell_short() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "D"]);
    rig.resident("A");
    rig.park("A", 30_000);
    rig.resident("B");
    rig.park("B", 30_000);
    rig.claim_weights("D");
    rig.measured("D", 60_000);

    // Ending both parked copies could fit it, so A ends first...
    assert!(matches!(
        rig.make_room("D", &[], 0, Some(40_000)),
        ram::Room::Evict { .. }
    ));
    // ... and the re-read falls short of the sum: the load is refused on 9000.
    let error = match rig.make_room("D", &[], 0, Some(9_000)) {
        ram::Room::Refuse { error } => error,
        other @ (ram::Room::Go | ram::Room::Evict { .. }) => panic!("expected a refusal, got {other:?}"),
    };
    assert_eq!(
        error.to_string(),
        "D needs 60000 MiB of RAM, 9000 MiB available (floor 3072 MiB): not loaded"
    );
    // Only what was already decided is ended: B stays parked.
    assert_eq!(rig.evicted(), vec!["A"]);
}

/// Python: `tests/test_parking.py::Off::test_a_load_that_cannot_fit_is_refused_without_a_cache`
/// adapted: that router has no cache and no floor (`ram_floor_mib` 0, as one built
/// without `set_ram_floor`), and there is no HTTP body.
#[test]
fn a_load_that_cannot_fit_is_refused_without_a_cache() {
    let mut rig = Rig::new(0, 0, &["A", "B"]);
    rig.resident("A");
    rig.claim_weights("B");
    rig.measured("B", 60_000);

    let error = match rig.make_room("B", &[], 0, Some(40_000)) {
        ram::Room::Refuse { error } => error,
        other @ (ram::Room::Go | ram::Room::Evict { .. }) => panic!("expected a refusal, got {other:?}"),
    };
    assert_eq!(
        error.to_string(),
        "B needs 60000 MiB of RAM, 40000 MiB available (floor 0 MiB): not loaded"
    );
    assert_eq!(rig.engine_ops(), 0, "no engine started, ended or evicted");
    assert_eq!(
        rig.parked(),
        Vec::<&'static str>::new(),
        "with the cache off nothing is parked"
    );
}

/// A model that sizes its RAM to free loads without its full measured need (P6.13, no Python counterpart).
#[test]
fn a_model_that_sizes_its_ram_loads_when_its_full_need_cannot_fit() {
    let mut rig = Rig::new(0, 3072, &["A", "B"]);
    rig.resident("A");
    rig.claim_weights("B");
    rig.measured("B", 60_000);
    rig.sizes_ram_to_free("B");

    assert!(matches!(rig.make_room("B", &[], 0, Some(40_000)), ram::Room::Go));
    assert_eq!(rig.engine_ops(), 0);
    assert!(rig
        .log()
        .contains("B loads with 40000 MiB available (floor 3072 MiB) although it measured up to 60000 MiB"));
}

/// A model that sizes its RAM to free is still refused under the floor (P6.13, no Python counterpart).
#[test]
fn a_model_that_sizes_its_ram_is_still_refused_under_the_floor() {
    let mut rig = Rig::new(0, 3072, &["A", "B"]);
    rig.resident("A");
    rig.claim_weights("B");
    rig.measured("B", 60_000);
    rig.sizes_ram_to_free("B");

    let error = match rig.make_room("B", &[], 0, Some(2_000)) {
        ram::Room::Refuse { error } => error,
        other @ (ram::Room::Go | ram::Room::Evict { .. }) => panic!("expected a refusal, got {other:?}"),
    };
    assert_eq!(
        error.to_string(),
        "B needs 60000 MiB of RAM, 2000 MiB available (floor 3072 MiB): not loaded"
    );
}

/// A model that sizes its RAM to free still ends parked models that fit its need (P6.13, no Python counterpart).
#[test]
fn a_model_that_sizes_its_ram_still_ends_parked_models_that_fit_its_need() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "D"]);
    rig.resident("A");
    rig.park("A", 30_000);
    rig.resident("B");
    rig.park("B", 30_000);
    rig.claim_weights("D");
    rig.measured("D", 60_000);
    rig.sizes_ram_to_free("D");

    assert!(matches!(
        rig.make_room("D", &[], 0, Some(40_000)),
        ram::Room::Evict { .. }
    ));
    assert_eq!(rig.evicted(), vec!["A"]);
}

/// A model that sizes its RAM to free loads without ending parked models that could not fit its whole need (P6.13, no Python counterpart).
#[test]
fn a_model_that_sizes_its_ram_loads_without_ending_parked_models_that_cannot_fit() {
    let mut rig = Rig::new(100_000, 3072, &["A", "D"]);
    rig.resident("A");
    rig.park("A", 10_000);
    rig.claim_weights("D");
    rig.measured("D", 60_000);
    rig.sizes_ram_to_free("D");

    assert!(matches!(rig.make_room("D", &[], 0, Some(40_000)), ram::Room::Go));
    assert_eq!(rig.evicted(), Vec::<&'static str>::new());
    assert!(rig
        .log()
        .contains("D loads with 40000 MiB available (floor 3072 MiB) although it measured up to 60000 MiB"));
}

/// A model that sizes its RAM to free counts the RAM this load's wakes free toward the floor, the floor itself included (P6.13, no Python counterpart).
#[test]
fn a_model_that_sizes_its_ram_counts_the_ram_its_wake_frees() {
    let mut rig = Rig::new(0, 3072, &["A", "B"]);
    rig.resident("A");
    rig.claim_weights("B");
    rig.measured("B", 60_000);
    rig.sizes_ram_to_free("B");

    assert!(matches!(rig.make_room("B", &[], 2_000, Some(2_000)), ram::Room::Go));
    assert!(matches!(rig.make_room("B", &[], 1_072, Some(2_000)), ram::Room::Go));
    match rig.make_room("B", &[], 1_000, Some(2_000)) {
        ram::Room::Refuse { .. } => {}
        other @ (ram::Room::Go | ram::Room::Evict { .. }) => {
            panic!("expected a refusal, got {other:?}")
        }
    }
}

/// Python: adapted: rule R4.6 step 2's order: the in-memory need wins over the saved
/// one, and a replica nothing measured adds nothing to the sum a load is refused or
/// let through on.
#[test]
fn the_in_memory_need_wins_and_an_unmeasured_replica_adds_nothing() {
    let mut rig = Rig::new(0, 3072, &["E"]);
    let second = rig.add_replica("E");
    let (_model, primary) = rig.id("E");
    let measured = ledger_key("/packs/E.basalt", 1024, &[0], &[]);
    let unmeasured = ledger_key("/packs/E.basalt", 2048, &[0], &[]);
    rig.saved(&measured, 900_000);
    rig.claim_replica(primary, LoadKind::Weights);
    rig.claim_replica(second, LoadKind::Weights);
    // The primary measured 4000 this run, so the 900000 its key holds is not read;
    // the second replica measured nothing and nothing is saved under its key.
    rig.measured_on(primary, 4_000);
    let keys = [(primary, measured.clone()), (second, unmeasured)];

    // The sum is the primary's 4000, so 7100 - 4000 is above the floor. On the
    // 904000 the keys could add up to this would be a refusal.
    assert_eq!(rig.make_room("E", &keys, 0, Some(7_100)), ram::Room::Go);
    // And 4000 - not 904000 - is what refuses it when the RAM is short.
    let error = match rig.make_room("E", &keys, 0, Some(5_000)) {
        ram::Room::Refuse { error } => error,
        other @ (ram::Room::Go | ram::Room::Evict { .. }) => panic!("expected a refusal, got {other:?}"),
    };
    assert_eq!(
        error,
        Outcome::RamShort {
            model: "E".to_string(),
            need_mib: 4_000,
            available_mib: 5_000,
            floor_mib: 3072,
            wrapped: None,
        }
    );
}

// ----------------------------------------------------- the pool sum (R4.6) ----

/// Python: `tests/test_parking.py::MakeRoomPool::test_a_pool_makes_room_for_the_sum_of_its_replicas_needs`
#[test]
fn a_pool_makes_room_for_the_sum_of_its_replicas_needs() {
    let mut rig = Rig::new(100_000, 3072, &["A", "B", "C", "E"]);
    for name in ["A", "B", "C"] {
        rig.resident(name);
        rig.park(name, 30_000);
    }
    let second = rig.add_replica("E");
    let (e_model, primary) = rig.id("E");
    // E's two replicas load one after another, after one make room for both.
    rig.claim_replica(primary, LoadKind::Weights);
    rig.claim_replica(second, LoadKind::Weights);
    rig.measured_on(primary, 30_000);
    rig.measured_on(second, 30_000);
    assert_eq!(rig.driver.core().models[&e_model].replicas.len(), 2);

    assert!(matches!(
        rig.make_room("E", &[], 0, Some(40_000)),
        ram::Room::Evict { .. }
    ));
    assert!(matches!(
        rig.make_room("E", &[], 0, Some(52_000)),
        ram::Room::Evict { .. }
    ));
    assert_eq!(rig.make_room("E", &[], 0, Some(64_000)), ram::Room::Go);

    assert_eq!(rig.evicted(), vec!["A", "B"]);
    assert!(
        rig.log()
            .contains("parked A ended to make room for E (needs 60000 MiB, 40000 MiB available)"),
        "{}",
        rig.log()
    );
    assert!(
        rig.log()
            .contains("parked B ended to make room for E (needs 60000 MiB, 52000 MiB available)"),
        "{}",
        rig.log()
    );
}

/// Python: `tests/test_parking.py::MakeRoomPool::test_a_pool_credits_the_ram_its_parked_replica_s_wake_will_free`
/// adapted: the credit is what `make_room` is *given* (R4.6 step 3's `_waking`),
/// because the swap's claim takes the parked copy out of the books and the core
/// keeps no figure for what it held.
#[test]
fn a_pool_credits_the_ram_its_parked_replica_s_wake_will_free() {
    let mut rig = Rig::new(10_000, 3072, &["A", "B", "E"]);
    let second = rig.add_replica("E");
    let (_e_model, primary) = rig.id("E");
    rig.resident("A");
    rig.park("A", 2_000);
    rig.resident("B");
    // E's first replica is parked holding 3000 and wakes; its second one loads
    // weights and adds 5000.
    rig.park_replica(second, 3_000);
    rig.claim_replica(second, LoadKind::Wake);
    rig.claim_replica(primary, LoadKind::Weights);
    rig.measured_on(primary, 5_000);

    // Without the wake's 3000 the load cannot fit and A would have to go for
    // nothing: with it, 4000 + 2000 (A) + 3000 - 5000 is above the floor.
    assert!(matches!(
        rig.make_room("E", &[], 3_000, Some(4_000)),
        ram::Room::Evict { .. }
    ));
    assert_eq!(rig.make_room("E", &[], 3_000, Some(6_000)), ram::Room::Go);
    assert_eq!(rig.evicted(), vec!["A"], "ending A plus the wake's RAM is enough");
    assert!(matches!(
        rig.state_of(second),
        ReplicaState::Loading {
            kind: LoadKind::Wake,
            ..
        }
    ));
}

/// Python: `tests/test_parking.py::MakeRoom::test_a_wake_is_never_refused_for_ram`
/// adapted: the estimate half is ported in `ram_needs.rs`; what is pinned here is
/// the refusal half - the very need that refuses a weights load never refuses a
/// wake, whatever the RAM reads say, and a wake emits nothing at all.
#[test]
fn a_wake_is_never_refused_for_ram() {
    let mut rig = Rig::new(0, 3072, &["A"]);
    rig.resident("A");
    rig.measured("A", 110_000);

    // The same figures refuse a weights load outright...
    rig.claim_weights("A");
    assert!(matches!(
        rig.make_room("A", &[], 0, Some(1_000)),
        ram::Room::Refuse { .. }
    ));
    // ... and let a wake through: it moves the state back to VRAM and frees RAM.
    rig.claim_replica(rig.replica("A"), LoadKind::Wake);
    assert_eq!(rig.make_room("A", &[], 0, Some(1_000)), ram::Room::Go);
    assert_eq!(rig.engine_ops(), 0, "{}", rig.log());
}

/// Python: `tests/test_parking.py::OneModel::test_a_current_model_whose_engine_died_restarts_only_if_it_fits`
/// adapted: one model and no cache, as that fixture (its `Router([svc])` has no
/// budget); the restart's load is the claimed `Loading` replica, and "the engine
/// restarted" is the absence of a refusal.
#[test]
fn a_current_model_whose_engine_died_restarts_only_if_it_fits() {
    let mut rig = Rig::new(0, 3072, &["A"]);
    rig.resident("A");
    // Its first load measured 500000, and then its engine died.
    rig.measured("A", 500_000);
    rig.engine_died("A");
    rig.claim_weights("A");

    let error = match rig.make_room("A", &[], 0, Some(1_000)) {
        ram::Room::Refuse { error } => error,
        other @ (ram::Room::Go | ram::Room::Evict { .. }) => panic!("expected a refusal, got {other:?}"),
    };
    assert_eq!(
        error.to_string(),
        "A needs 500000 MiB of RAM, 1000 MiB available (floor 3072 MiB): not loaded"
    );
    assert_eq!(rig.engine_ops(), 0, "the engine never started");

    // It fits now: the engine restarts.
    assert_eq!(rig.make_room("A", &[], 0, Some(1_000_000)), ram::Room::Go);
}

/// Python: `tests/test_parking.py::OneModelSaved::test_a_saved_need_that_does_not_fit_refuses_the_load_and_never_starts_the_engine`
/// adapted: the ledger is the core's slots, filled by `ram::load_ledger` at start
/// (task 10a), and the load's key is the actor's (R4.4), so the refusal is asked
/// with the pair.
#[test]
fn a_saved_need_that_does_not_fit_refuses_the_load_and_never_starts_the_engine() {
    let mut rig = Rig::new(0, 3072, &["A"]);
    let key = ledger_key("/tmp/x/A.basalt", 1024, &[0], &["--resident-experts"]);
    rig.saved(&key, 1_000_000_000);
    let replica = rig.replica("A");
    rig.claim_weights("A");

    let error = match rig.make_room("A", &[(replica, key.clone())], 0, Some(1_000)) {
        ram::Room::Refuse { error } => error,
        other @ (ram::Room::Go | ram::Room::Evict { .. }) => {
            panic!("expected a refusal from the saved need, got {other:?}")
        }
    };
    assert_eq!(
        error.to_string(),
        "A needs 1000000000 MiB of RAM, 1000 MiB available (floor 3072 MiB): not loaded"
    );
    assert_eq!(rig.engine_ops(), 0, "the engine never started");

    // A key the ledger does not know (a changed launch flag, R4.4) is no need, so
    // nothing refuses the load.
    let other = ledger_key("/tmp/x/A.basalt", 1024, &[0], &["--no-resident-experts"]);
    assert_eq!(rig.make_room("A", &[(replica, other)], 0, Some(1_000)), ram::Room::Go);
}

/// Python: adapted: rule R4.9's `_make_room` half - a RAM figure that cannot be read
/// makes the room check proceed; nothing is ended and nothing is refused on it. (The
/// `short_of_ram` half of R4.9 is `unreadable_ram_leaves_the_parked_models_alone`.)
#[test]
fn a_load_proceeds_when_the_ram_cannot_be_read() {
    let mut rig = Rig::new(10_000, 3072, &["A", "D"]);
    rig.resident("A");
    rig.park("A", 3_000);
    rig.claim_weights("D");
    rig.measured("D", 500_000);

    assert_eq!(
        rig.make_room("D", &[], 0, None),
        ram::Room::Go,
        "no reading, no refusal"
    );
    assert_eq!(rig.engine_ops(), 0, "and nothing was ended: {}", rig.log());
    assert_eq!(rig.parked(), vec!["A"]);
}

// ------------------------------------------------- the floor guard (R4.8) ----

/// Python: `tests/test_parking.py::Parking::test_low_ram_ends_the_least_recently_used_parked_model`
/// adapted: the Python's `guard_once()` with a patched `available_ram_mib` is the
/// same call with the figure in it, and the `unparked ... freed` line it reads comes
/// from `_evict`, which is task 11a's; what is pinned is which model goes, that the
/// line says the floor, and that a RAM figure at or above the floor ends nothing.
#[test]
fn low_ram_ends_the_least_recently_used_parked_model() {
    let mut rig = Rig::new(10_000, 3072, &["A", "B", "C"]);
    for name in ["A", "B", "C"] {
        rig.resident(name);
        rig.park(name, 3_000);
    }

    let effects = rig.guard_once(Some(1_000));
    assert_eq!(rig.evicted(), vec!["A"], "the least recently used goes first");
    assert!(
        rig.log().contains("under the 3072 MiB floor"),
        "the guard says why: {}",
        rig.log()
    );
    assert_eq!(
        effects.iter().filter(|e| matches!(e, Effect::StartOp { .. })).count(),
        1,
        "at most one: {effects:?}"
    );

    // The RAM is fine again: the guard ends nothing.
    let effects = rig.guard_once(Some(50_000));
    assert!(effects.is_empty(), "{effects:?}");
    assert_eq!(rig.evicted(), vec!["A"], "and nothing more went");
}

/// Python: `tests/test_parking.py::Parking::test_low_ram_ends_the_least_recently_used_parked_model`
/// half of it: a RAM figure that cannot be read guesses nothing (R4.9), and neither
/// does the beat.
#[test]
fn unreadable_ram_leaves_the_parked_models_alone() {
    let mut rig = Rig::new(10_000, 3072, &["A", "B"]);
    for name in ["A", "B"] {
        rig.resident(name);
        rig.park(name, 3_000);
    }

    assert!(
        rig.guard_once(None).is_empty(),
        "the guard does nothing on a reading it cannot read"
    );
    rig.reading(None);
    assert_eq!(rig.beat(), vec![], "nor does its beat evict");
    assert_eq!(rig.evicted(), Vec::<&'static str>::new());
    assert_eq!(rig.parked(), vec!["A", "B"]);
}

/// Python: `tests/test_parking.py::Parking::test_guard_evicting_target_around_swap_does_not_crash_and_loads_cold`
/// adapted: that test's race is two threads and the core has one owner, so what is
/// ported is what the race was meant to protect: a guard beat that fires around a
/// swap ends at most one parked model, never the model the swap is waking (it left
/// the cache at S1 step 2), and the target still comes up.
#[test]
fn a_guard_beat_around_a_swap_never_ends_the_target_and_loads_it_cold() {
    let mut rig = Rig::new(10_000, 3072, &["A", "E"]);
    rig.resident("A");
    rig.park("A", 3_000);
    rig.resident("E");
    // The swap took E's parked copy out of the cache and is waking it.
    rig.wake_claim("E");

    // The beat fires with the RAM under the floor: one model goes, and it is A.
    rig.reading(Some(1_000));
    let effects = rig.beat();
    assert_eq!(rig.evicted(), vec!["A"], "at most one, and never the target");
    assert_eq!(
        effects.iter().filter(|e| matches!(e, Effect::StartOp { .. })).count(),
        1
    );
    assert!(matches!(
        rig.state_of(rig.replica("E")),
        ReplicaState::Loading {
            kind: LoadKind::Wake,
            ..
        }
    ));
    // The message's real claim, and the books as R3.4 leaves them: the woken copy E
    // was never in them (the swap's claim took it out at S1 step 2), and neither is
    // A - the guard's ending took its book when it was booked, which is the Python's
    // `_evict` order (`serve/router.py` L1572-1580: `held = self.cache.take(svc)`
    // then `svc.evict()`).
    let books = rig.parked();
    assert!(
        !books.contains(&"E") && !books.contains(&"A"),
        "the woken copy was never in the books, and A's ending took its book: {books:?}"
    );

    // E's wake is never refused, so the swap finishes on it.
    assert_eq!(rig.make_room("E", &[], 3_000, Some(1_000)), ram::Room::Go);
}

/// Python: adapted: rule R4.8's beat: while the cache is on the core arms its next
/// look `GUARD_BEAT_S` ahead, and with the cache off the guard never runs - the
/// Python starts its guard thread only when there is a cache (server.py 760-761).
#[test]
fn the_guard_beats_only_while_the_cache_is_on() {
    // Cache off: a beat ends nothing and arms nothing.
    let mut off = Rig::new(0, 3072, &["A"]);
    off.resident("A");
    off.park("A", 3_000);
    off.reading(Some(1_000));
    off.beat();
    assert_eq!(off.evicted(), Vec::<&'static str>::new(), "no cache, no guard");
    assert_eq!(off.driver.core().next_deadline, None, "and nothing is armed");

    // Cache on: the beat ends the LRU under the floor and arms the next beat.
    let mut on = Rig::new(10_000, 3072, &["A"]);
    on.resident("A");
    on.park("A", 3_000);
    on.reading(Some(1_000));
    on.beat();
    assert_eq!(on.evicted(), vec!["A"]);
    let armed = on.driver.core().next_deadline.expect("the guard armed its next beat");
    assert_eq!(armed, on.driver.now() + GUARD_BEAT_S, "the next beat is one beat ahead");
}

/// Python: adapted: R3.4's `_evict` takes the book first and only then ends the
/// engine (`serve/router.py` L1572-1580: `held = self.cache.take(svc)` then
/// `svc.evict()`), and R3.1's books are what every victim loop reads - so a copy
/// whose ending is under way is not room any more and no loop names it again. The
/// room check and the floor guard book their ending through `ram::room`'s
/// `book_evict`, which is the same door: a hold drain's `_end_parked_on`
/// (L1582-1595), which walks the books and ends what stands on the holder's cards,
/// must not find the copy a second time and book a second `Evict` on it (design.md
/// §4.1: one live op per replica, and the invariant `TwoLiveOps`).
#[test]
fn an_ending_the_guard_booked_takes_the_book_so_no_drain_ends_the_copy_again() {
    let mut rig = Rig::new(10_000, 3072, &["A", "D"]);
    rig.resident("A");
    rig.park("A", 3_000);
    // A stands on card 0, which a reservation is about to hold (R3.6).
    let standing = rig.replica("A");
    rig.driver
        .core_mut()
        .replicas
        .get_mut(&standing)
        .expect("the replica")
        .cards = Some(BTreeSet::from([0]));

    // The floor guard ends A under the floor.
    let effects = rig.guard_once(Some(1_000));
    assert_eq!(rig.evicted(), vec!["A"], "the guard ended it");
    assert_eq!(
        effects.iter().filter(|e| matches!(e, Effect::StartOp { .. })).count(),
        1,
        "and only once: {effects:?}"
    );
    // The book left when the ending was booked, so A is not parked any more.
    assert!(rig.parked().is_empty(), "the ending took the book: {:?}", rig.parked());

    // The drain of the cards A stood on ends nothing: A is out of the books, so no
    // second `Evict` is booked on it and the core still holds one live op per
    // replica.
    let now = rig.driver.now();
    let mut drained = Vec::new();
    park::evict::end_parked_on(rig.driver.core_mut(), &BTreeSet::from([0]), now, &mut drained);
    assert!(
        !drained.iter().any(|e| matches!(e, Effect::StartOp { .. })),
        "the drain ended nothing: {drained:?}"
    );
    rig.driver.assert_invariants();
}

// ------------------------------------------------------------ the floor (R4.7) ----

/// Python: `tests/test_parking.py::Setting::test_the_floor_is_the_highest_reserve_and_a_margin_and_the_start_line_says_so`
/// adapted: the start line is the server's (task 12a); the core keeps the figure.
#[test]
fn the_floor_is_the_highest_reserve_plus_a_margin() {
    assert_eq!(ram::floor_of(&[Some(2_048), Some(8_192), None]), 8_192 + 1_024);
    assert_eq!(ram::floor_of(&[Some(2_048), None]), 2_048 + 1_024);
    // No model names a reserve: the default reserve and the margin, which is what
    // the Python's start line prints.
    assert_eq!(ram::floor_of(&[None, None]), 3_072);
    assert_eq!(ram::floor_of(&[]), 3_072);
    assert_eq!(Config::default().ram_floor_mib, ram::floor_of(&[None]));
}

/// Python: `tests/test_parking.py::Setting::test_the_floor_is_computed_with_the_cache_off_too`
/// adapted: `ram_floor_of` sees only the reserves; the rig shows the same figure
/// reaching a router whose cache is off, where it still refuses a load.
#[test]
fn the_floor_is_computed_with_the_cache_off_too() {
    let floor = ram::floor_of(&[Some(4_096)]);
    assert_eq!(floor, 5_120);
    let mut rig = Rig::new(0, floor, &["A"]);
    rig.resident("A");
    rig.measured("A", 4_500);
    rig.claim_weights("A");
    let error = match rig.make_room("A", &[], 0, Some(5_000)) {
        ram::Room::Refuse { error } => error,
        other @ (ram::Room::Go | ram::Room::Evict { .. }) => {
            panic!("a load that eats into the floor is refused with the cache off, got {other:?}")
        }
    };
    assert_eq!(
        error,
        Outcome::RamShort {
            model: "A".to_string(),
            need_mib: 4_500,
            available_mib: 5_000,
            floor_mib: 5_120,
            wrapped: None,
        }
    );
}

// ------------------------------------------------- the swap's own room (S1) ----
//
// Task M-C3 wires `make_room` into the two places a weights load starts - S1 step 7
// and the F9 load path - so the tests below drive the swap the way the Python's
// `chat` does instead of calling `make_room` directly. The rig's `chat`, `settle`
// and `reading` are the fixture's `chat`, its engine answers and its patched
// `available_ram_mib`.

/// The op of the first effect since a mark that starts `kind` (the rig's read of
/// the engine's event log).
fn op_of(effects: &[Effect], kind: OpKind) -> Option<OpId> {
    effects.iter().find_map(|effect| match effect {
        Effect::StartOp { op, kind: at, .. } if *at == kind => Some(*op),
        Effect::Reply(_)
        | Effect::StartOp { .. }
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

/// The engine operations an effect list started, as `(replica, kind)` pairs in order
/// (the Python's `start`, `end` and `evict` events together).
fn started(effects: &[Effect]) -> Vec<(ReplicaId, OpKind)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::StartOp { replica, kind, .. } => Some((*replica, *kind)),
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

/// The turns a `Reply::Failed` named, with the error (F4's `_fail_batch`).
fn failed(effects: &[Effect]) -> Vec<(TurnId, Outcome)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(flowtilla_router::core::types::Reply::Failed { turn, error }) => Some((*turn, error.clone())),
            Effect::Reply(_)
            | Effect::StartOp { .. }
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

/// The `credit_mib` the `StartOp` of `replica`'s load carried, or `None` where no
/// load of it started.
fn credit_of(effects: &[Effect], replica: ReplicaId) -> Option<u64> {
    effects.iter().find_map(|effect| match effect {
        Effect::StartOp {
            replica: at,
            kind: OpKind::Load,
            credit_mib,
            ..
        } if *at == replica => Some(*credit_mib),
        Effect::Reply(_)
        | Effect::StartOp { .. }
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

/// Python: `tests/test_parking.py::MakeRoomPool::test_a_pool_credits_the_ram_its_parked_replica_s_wake_will_free`,
/// the credit half of it through the swap (rule R4.6 step 3, `docs/design.md` §4.2
/// #6: per replica, once): the claim at S1 step 2 takes the parked target out of
/// the cache books, so the figure the credit reads is gone by S1 step 7 - which is
/// why the swap keeps it, and why the wake's start carries it.
#[test]
fn a_swap_credits_the_ram_its_parked_target_s_wake_will_free() {
    let mut rig = Rig::new(10_000, 3072, &["A", "B"]);
    rig.chat("A");
    rig.chat("B");
    assert_eq!(rig.parked(), vec!["A"], "the fixture parked A holding {HELD}");

    // The swap back to A: its parked copy leaves the books and is claimed for the
    // wake (S1 step 2), and the old B is parked instead of ended (S7).
    let mark = rig.driver.mark();
    let turn = rig.driver.join(rig.model("A"));
    let park = op_of(rig.driver.effects_since(mark), OpKind::Park).expect("the swap parks the old");
    let effects = rig.driver.complete_op(park, Ok(OpResult::Parked { held_mib: HELD }));

    // The old is out, so S1 step 7 runs and A's wake starts: it carries the RAM its
    // parked state held, the figure the claim took out of the books at step 2.
    assert_eq!(
        credit_of(&effects, rig.replica("A")),
        Some(HELD),
        "the wake is credited the RAM it frees: {effects:?}"
    );
    let _ = turn;
    rig.driver.assert_invariants();
}

/// Python: adapted: rule S1's exception path (`serve/router.py` L1512-1518) met at
/// R4.6 step 5's refusal: the swap of a pool whose weights replica cannot fit ends
/// before the pool's wake ran, so the replica S1 step 2 claimed for that wake is
/// not left claimed and bookless - it goes back to the cache asleep, the way
/// `schedule::swap::ended_old` hands back on any other failed op of the swap -
/// holding what it held: the claim took its book and its figure out of the cache
/// at S1 step 2, and the figure the swap took at its opening is the swap's own
/// record (`Swap::waking`, task M-C3), which is what the book comes back with.
#[test]
fn a_refused_pool_load_returns_its_claimed_wake_to_the_cache() {
    let mut rig = Rig::new(100_000, 3072, &["A", "E"]);
    let second = rig.add_replica("E");
    let (_e_model, primary) = rig.id("E");
    // E's second replica is parked holding 3000, so S1 step 2 claims it for a wake
    // and takes it out of the books; its primary loads weights and needs 60000,
    // which nothing can make room for - no other parked copy, and a reading of
    // 1000 with the wake's 3000 credited.
    rig.park_replica(second, 3_000);
    rig.measured_on(primary, 60_000);
    rig.reading(Some(1_000));

    let mark = rig.driver.mark();
    let turn = rig.driver.join(rig.model("E"));
    let since = rig.driver.effects_since(mark);

    // The refusal is F1's transaction, and R4.10 keeps its type through F2.
    let failures = failed(since);
    assert_eq!(
        failures
            .iter()
            .map(|(at, error)| (*at, error.to_string()))
            .collect::<Vec<_>>(),
        vec![(
            turn,
            "E did not load: E needs 60000 MiB of RAM, 1000 MiB available (floor 3072 MiB): not loaded".to_string()
        )],
        "F1 fails the head's batch once, with F2's text"
    );
    assert!(
        matches!(failures[0].1, Outcome::RamShort { .. }),
        "the refusal keeps its type: {failures:?}"
    );
    // Nothing was started or ended: the refusal comes before the engine start.
    assert!(
        !started(since)
            .iter()
            .any(|(_, kind)| matches!(kind, OpKind::Load | OpKind::Evict)),
        "nothing was started or ended: {since:?}"
    );

    // S1's exception path, the parked half: the claimed wake is parked again and
    // its book is back, so the next turn wakes it instead of finding a replica
    // claimed with nothing in the books for it - and the book carries the figure
    // the parked copy held when the claim took it out of the books, not 0.
    assert!(
        matches!(rig.state_of(second), ReplicaState::Parked { held_mib: 3_000, .. }),
        "the claimed wake is parked again holding what it held: {:?}",
        rig.state_of(second)
    );
    assert_eq!(
        rig.driver.core().cache.held_mib(&second),
        Some(3_000),
        "and its book is back in the cache holding 3000 MiB: {:?}",
        rig.driver.core().cache.entries
    );
    assert!(
        matches!(rig.state_of(primary), ReplicaState::Cold),
        "the refused replica is cold: {:?}",
        rig.state_of(primary)
    );
    assert!(rig.driver.core().swap.is_none(), "F1: the refused swap is cleared");
    rig.driver.assert_invariants();
}

/// Python: adapted: rule R4.8's `GUARD_BEAT_S` - the guard thread sleeps the beat
/// before every look (`start_guard`, `serve/router.py` L1146-1152), so a `Tick`
/// that comes sooner, because another owner armed it, does not look at the RAM
/// again: the beat is at most every 2 s, not every `Tick`.
#[test]
fn the_floor_guard_beats_at_most_every_two_seconds() {
    let mut rig = Rig::new(10_000, 3072, &["A", "B"]);
    for name in ["A", "B"] {
        rig.resident(name);
        rig.park(name, 3_000);
    }
    rig.reading(Some(1_000));

    rig.beat();
    assert_eq!(rig.evicted(), vec!["A"], "the first beat looks and ends one");
    rig.answer("A");

    // A is out of the books now, so a beat that ran would end B: a Tick inside the
    // beat must not look at all.
    let sooner = rig.beat();
    assert!(
        sooner.is_empty(),
        "the guard beats at most every {GUARD_BEAT_S:?}, and this Tick came sooner: {sooner:?}"
    );
    assert_eq!(rig.evicted(), vec!["A"], "and nothing more went");
    assert_eq!(rig.parked(), vec!["B"], "B is still parked");

    // At the beat it looks again, and ends the next one.
    rig.advance(GUARD_BEAT_S);
    assert_eq!(rig.evicted(), vec!["A", "B"], "the next beat ends the next one");
}

/// Python: `tests/test_parking.py::OneModelSaved::test_a_saved_need_that_does_not_fit_refuses_the_load_and_never_starts_the_engine`
/// through the swap (task M-C3 item 4): the ledger key needs the pack's real path and
/// the engine's launch words, which only the actor can read, so they are the model's
/// config's at registration and [`ram::need_keys`] builds the key from them with the
/// size and the cards the replica carries (R4.4). A key the ledger does not know is no
/// need, so nothing refuses the load - the direct test above pins that half.
#[test]
fn a_saved_need_refuses_the_load_before_the_engine_starts() {
    let mut rig = Rig::new(0, 3072, &["A", "B"]);
    rig.chat("B");
    let (model, replica) = rig.id("A");
    // The model's config at registration: the pack's real path and the launch words,
    // with the size and the cards the replica already carries.
    {
        let core = rig.driver.core_mut();
        let entry = core.models.get_mut(&model).expect("the model");
        entry.pack = Some("/packs/A.basalt".to_string());
        entry.flags = Some(vec!["--resident-experts".to_string()]);
        let one = core.replicas.get_mut(&replica).expect("the replica");
        one.size_bytes = Some(1024);
        one.cards = Some(BTreeSet::from([0]));
    }
    rig.saved(
        &ledger_key("/packs/A.basalt", 1024, &[0], &["--resident-experts"]),
        1_000_000_000,
    );
    rig.reading(Some(1_000));

    let mark = rig.driver.mark();
    rig.driver.join(model);
    // The old B ends (the cache is off, so S7 ends it), and step 7 then refuses on
    // the need a previous start saved under this key.
    rig.answer_kind(OpKind::Unload);
    let since = rig.driver.effects_since(mark);
    let started = started(since);
    assert!(
        !started.iter().any(|(at, kind)| *at == replica && *kind == OpKind::Load),
        "the engine never started: {started:?}"
    );
    assert_eq!(
        failed(since).first().map(|(_, error)| error.to_string()),
        Some(
            "A did not load: A needs 1000000000 MiB of RAM, 1000 MiB available (floor 3072 MiB): not loaded"
                .to_string()
        ),
        "the saved need is what refused it"
    );
    rig.driver.assert_invariants();
}

/// Python: adapted: rule R4.2's hook on the direct load path - `Service.
/// _ensure_loaded` calls `before_weights` right before the engine start, so the F9
/// `/v1/load` of a model whose weights do not fit is refused too and its engine never
/// starts (task M-C3 item 1). The model is `current` and its engine died without the
/// router seeing it, which is the state F7's restart reads.
#[test]
fn a_v1_load_is_refused_before_its_engine_starts_when_the_weights_do_not_fit() {
    let mut rig = Rig::new(0, 3072, &["A"]);
    rig.resident("A");
    let replica = rig.replica("A");
    // Its engine died without the router seeing it, which leaves the model a resident
    // and its engine `Cold` (`placements::on_process_exited`), and `load_engine`'s
    // `open` arm takes that.
    rig.driver
        .core_mut()
        .replicas
        .get_mut(&replica)
        .expect("the replica")
        .state = ReplicaState::Cold;
    rig.measured("A", 60_000);
    rig.reading(Some(1_000));

    let mark = rig.driver.mark();
    let turn = rig.driver.core().next_turn();
    let effects = rig.driver.step(Event::Load(Load {
        turn,
        model: rig.model("A"),
    }));
    let started = started(rig.driver.effects_since(mark));
    assert!(
        !started.iter().any(|(at, kind)| *at == replica && *kind == OpKind::Load),
        "the engine never started: {started:?}"
    );
    assert_eq!(
        failed(&effects).first().map(|(_, error)| error.to_string()),
        Some("A did not load: A needs 60000 MiB of RAM, 1000 MiB available (floor 3072 MiB): not loaded".to_string()),
        "F9 answers the refusal with F2's text"
    );
    assert!(
        rig.driver.core().boot_error.contains_key(&rig.model("A")),
        "the boot error is kept for the requests that waited for that start"
    );
    rig.driver.assert_invariants();
}
