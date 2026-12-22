//! Helpers shared by the `flowtilla-router` Core-level tests.

// Each test binary gets its own copy of this module and uses a part of it.
// `cards` wraps a `BTreeSet` in the `Cards` option S6 reads, as the hold tests'
// own copies of it do; the rest of the fixtures are read by one binary each.
#![allow(dead_code, clippy::expect_used, clippy::unnecessary_wraps)]

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_router::actor::{ReplyWaiter, RouterError};
use flowtilla_router::core::state::{Config, Core, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Card, CardRow, Cards, Effect, Event, Generation, HoldId, ModelId, Need, OpId, OpKind, OpResult, Outcome,
    PlacementId, Release, ReplicaId, ReplicaState, Reply, Reserve, ReserveAnswer, TurnId, TurnState, Unload, Views,
};
use flowtilla_router::driver::Driver;

/// A replica of `model` with nothing running on it (T12, P1): the state a
/// registered model that has not loaded starts in, with the cards it may load
/// on when the test names them and `None` where it says nothing.
pub fn cold_replica(core: &mut Core, model: ModelId, cards: Cards) -> ReplicaId {
    let replica = core.next_replica();
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Cold,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards,
        },
    );
    replica
}

/// Register `model` over `replicas` on `placements`, with nothing loaded on it
/// and no pick of its own (T12, P1): what the start-up registry leaves a model
/// that has not loaded.
pub fn registered_model(
    core: &mut Core,
    name: &str,
    model: ModelId,
    replicas: Vec<ReplicaId>,
    placements: Vec<PlacementId>,
) -> ModelId {
    core.models
        .insert(model, Model::new(name.to_string(), replicas, placements));
    model
}

// ------------------------------------------------- the holds fixtures (R2.x) ----
//
// The card-hold tests (9a-9d, 9b) stand the same books up over and over: a
// co-resident driver, a resident model, a placed model, a parked one, a reserve
// and a release, and the three readings the effects and the core are asked
// for. They live here so `holds_booking.rs`, `holds_review.rs` and
// `holds_drain.rs` do not each carry a copy (the task's rule: shared helpers in
// `tests/common/mod.rs`).

/// A driver over a co-resident core (R2.2 step 5 needs it on).
pub fn driver_co() -> Driver {
    Driver::new(Config {
        co_resident: true,
        ..Config::default()
    })
}

/// A co-resident driver with the model cache on, as `CardHoldParked`'s
/// `set_cache(10_000, 0)`.
pub fn driver_cache() -> Driver {
    Driver::new(Config {
        co_resident: true,
        cache_mib: 10_000,
        ..Config::default()
    })
}

/// The Python's `cards([c, ..])`: the cards of a replica or placement.
pub fn cards(list: &[Card]) -> Cards {
    Some(BTreeSet::from_iter(list.iter().copied()))
}

/// A model resident on `cards` with one engine (T12): what a finished load
/// leaves behind, so a reserve can be booked beside it - or, on the same cards,
/// so a hold booked there waits for it instead of draining (R2.3).
pub fn resident(core: &mut Core, name: &str, cards: Cards) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = core.next_replica();
    let generation = core.next_generation();
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: None,
                generation,
                // two engines may not claim one pid (invariant): one per replica.
                pid: Some(u32::try_from(replica.0).expect("a small pid").saturating_add(1000)),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards,
        },
    );
    core.models
        .insert(model, Model::new(name.to_string(), vec![replica], Vec::new()));
    core.residents.push(model);
    core.current = Some(model);
    (model, replica)
}

/// A model registered with one engine and the named placements (R1.7): the
/// Python's `self.placed(name, cards)`.
pub fn placed(driver: &mut Driver, name: &str, card_sets: &[&[Card]]) -> (ModelId, ReplicaId, Vec<PlacementId>) {
    let model = driver.core().next_model();
    let mut placements = Vec::new();
    for cards in card_sets {
        let placement = driver.core().next_placement();
        driver.core_mut().placements.insert(
            placement,
            Placement {
                group: 0,
                cards: Some(cards.iter().copied().collect()),
                gpu_mode: None,
            },
        );
        placements.push(placement);
    }
    let replica = cold_replica(
        driver.core_mut(),
        model,
        card_sets.first().map(|cards| cards.iter().copied().collect()),
    );
    registered_model(driver.core_mut(), name, model, vec![replica], placements.clone());
    (model, replica, placements)
}

/// A model parked on `card` with a second placement free on the other cards (the
/// Python's parkable `D` after `A` took its card): a `Parked` engine, its book in
/// the cache, and `card` its active placement.
pub fn parked_model(
    driver: &mut Driver,
    name: &str,
    card: Card,
    held_mib: u64,
    other: &[Card],
) -> (ModelId, ReplicaId, [PlacementId; 2]) {
    let model = driver.core().next_model();
    let held = driver.core().next_placement();
    let free = driver.core().next_placement();
    driver.core_mut().placements.insert(
        held,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([card])),
            gpu_mode: None,
        },
    );
    driver.core_mut().placements.insert(
        free,
        Placement {
            group: 0,
            cards: Some(other.iter().copied().collect()),
            gpu_mode: None,
        },
    );
    let generation = driver.core().next_generation();
    let replica = driver.core().next_replica();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Parked {
                placement: Some(held),
                generation,
                held_mib,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: Some(BTreeSet::from([card])),
        },
    );
    let mut entry = Model::new(name.to_string(), vec![replica], vec![held, free]);
    entry.active = Some(held);
    driver.core_mut().models.insert(model, entry);
    driver.core_mut().cache.entries.push((replica, held_mib));
    (model, replica, [held, free])
}

/// A pool of one `Service` per card, sharing its state (the Python's
/// `CardHoldReview::pool`): `primary` on `cards[0]` and one replica per card
/// The state of `replica`'s engine, set by hand: a `ReplicaState::Stuck` one is
/// the Core-level engine that cannot be ended (the Python's `NoUnload`).
pub fn engine_state(driver: &mut Driver, replica: ReplicaId, state: ReplicaState) {
    driver.core_mut().replicas.get_mut(&replica).expect("the engine").state = state;
}

/// A POST /v1/cards reserve (R2.2): the event the handler sends, with the turn
/// id it took from the core's counter.
pub fn reserve(driver: &mut Driver, cards: &[Card], holder: &str, pid: Option<u32>) -> Vec<Effect> {
    let turn = driver.core().next_turn();
    driver.step(Event::Reserve(Reserve {
        cards: cards.to_vec(),
        holder: holder.to_string(),
        pid,
        turn,
    }))
}

/// A POST /v1/cards release (R2.6).
pub fn release(driver: &mut Driver, cards: &[Card], holder: Option<&str>) -> Vec<Effect> {
    driver.step(Event::Release(Release {
        cards: cards.to_vec(),
        holder: holder.map(str::to_string),
    }))
}

/// A `GET /v1/cards` (R2.9).
pub fn cards_view(driver: &mut Driver) -> Vec<CardRow> {
    let effects = driver.step(Event::Views(Views::Cards));
    effects
        .iter()
        .find_map(|effect| match effect {
            Effect::Reply(Reply::Cards(rows)) => Some(rows.clone()),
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
        .expect("the GET answers its rows")
}

/// The `Reply::Reserved`s an effect list carries, in order (R2.5).
pub fn reserved(effects: &[Effect]) -> Vec<(HoldId, ReserveAnswer)> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Reply(Reply::Reserved { hold, answer, .. }) => Some((*hold, answer.clone())),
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

/// The request ended and the engine released it (T11): the running turn goes.
pub fn end_turn(driver: &mut Driver, turn: TurnId) {
    let (replica, generation) = match &driver.core().turns.get(&turn).expect("the turn").state {
        TurnState::Running { replica, generation } => (*replica, *generation),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => panic!("turn {turn:?} is not running"),
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
}

/// The engine operations an effect list starts, in order (nothing was drained
/// when it is empty): the Python's `("start", name)` / `("end", name)` events,
/// which is what its `order()` and `events` read.
pub fn started_ops(effects: &[Effect]) -> Vec<(ReplicaId, OpKind)> {
    effects.iter().filter_map(started_op).collect()
}

/// One effect as a started engine operation, or `None` for the other five.
fn started_op(effect: &Effect) -> Option<(ReplicaId, OpKind)> {
    match effect {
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
    }
}

/// Every effect the driver has logged so far, as started engine operations.
pub fn all_started(driver: &Driver) -> Vec<(ReplicaId, OpKind)> {
    started_ops(driver.effects())
}

/// Every log line, joined (the Python's `self.out.getvalue()`).
pub fn logs(effects: &[Effect]) -> String {
    effects.iter().filter_map(log_line).collect::<Vec<_>>().join("\n")
}

/// One effect as a log line, or `None` for the other five.
fn log_line(effect: &Effect) -> Option<&str> {
    match effect {
        Effect::Log { line } => Some(line),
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
    }
}

/// The id of the (one) hold standing for `card`, when one does.
pub fn hold_on_card(driver: &Driver, card: Card) -> HoldId {
    *driver
        .core()
        .holds
        .iter()
        .find(|(_, hold)| hold.cards.contains(&card))
        .expect("the card is held")
        .0
}

/// The holder standing for `card` on the hold records, as the GET would show
/// it (R2.9's `reserved_by` read from `Core::holds`).
pub fn reserved_by(driver: &Driver, card: Card) -> Option<String> {
    driver
        .core()
        .holds
        .values()
        .find(|hold| hold.cards.contains(&card))
        .map(|hold| hold.holder.clone())
}

/// The answer window of R2.5 as a clock jump.
pub const WINDOW: Duration = flowtilla_router::bounds::HOLD_ANSWER_S;

// ------------------------------------------------ the 15c sweep fixtures ----
//
// The load-path shapes the parity sweep needs over and over: a resident engine
// on a pid the test names, a cold model, the model's primary, and the four
// readings of an effect list (the op of a kind it started, the unload's answer,
// the turns it granted, the turns it failed).

/// A model whose engine is `Resident` on the process `pid`, `current` and
/// resident (T12): what a finished load leaves behind, on the pid the test
/// names to the actor.
pub fn resident_with_pid(driver: &mut Driver, name: &str, pid: u32) -> (ModelId, ReplicaId) {
    let (model, replica) = resident(driver.core_mut(), name, None);
    if let Some(entry) = driver.core_mut().replicas.get_mut(&replica) {
        if let ReplicaState::Resident { pid: standing, .. } = &mut entry.state {
            *standing = Some(pid);
        }
    }
    (model, replica)
}

/// A registered model with one cold engine and no placements (T12, P1): what
/// start-up leaves a model that has not loaded.
pub fn cold_model(driver: &mut Driver, name: &str) -> ModelId {
    let model = driver.core().next_model();
    let replica = cold_replica(driver.core_mut(), model, None);
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new())
}

/// The model's first engine, its primary (P1).
pub fn primary(driver: &Driver, model: ModelId) -> ReplicaId {
    driver
        .core()
        .models
        .get(&model)
        .expect("the model")
        .replicas
        .first()
        .copied()
        .expect("the model has an engine")
}

/// The last `StartOp` of `kind` among `effects`, or `None` where none stands.
pub fn started_op_of(effects: &[Effect], kind: OpKind) -> Option<OpId> {
    effects.iter().rev().find_map(|effect| match effect {
        Effect::StartOp { op, kind: started, .. } if *started == kind => Some(*op),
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

/// The answer of the (one) `Reply::Unloaded` among the effects (F10).
pub fn unload_result(effects: &[Effect]) -> Option<OpResult> {
    effects.iter().find_map(|effect| match effect {
        Effect::Reply(Reply::Unloaded { result, .. }) => Some(result.clone()),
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

/// The turns an effect list carries, as (turn, the failure's outcome when it
/// failed) (T10, F4): one walk, the two reads below share.
fn turns(effects: &[Effect]) -> Vec<(TurnId, Option<Outcome>)> {
    let mut found = Vec::new();
    for effect in effects {
        match effect {
            Effect::Reply(Reply::Granted { turn, .. }) => found.push((*turn, None)),
            Effect::Reply(Reply::Failed { turn, error }) => found.push((*turn, Some(error.clone()))),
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
            | Effect::SwapNote(_) => {}
        }
    }
    found
}

/// The turns the effects granted, in order (T10).
pub fn granted(effects: &[Effect]) -> Vec<TurnId> {
    turns(effects).into_iter().map(|(turn, _)| turn).collect()
}

/// The turns the effects failed, as (turn, error), in order (T10, F4).
pub fn failed_turns(effects: &[Effect]) -> Vec<(TurnId, Outcome)> {
    turns(effects)
        .into_iter()
        .filter_map(|(turn, error)| error.map(|error| (turn, error)))
        .collect()
}

/// The generation the resident engine carries (T12): any other state is the
/// test's mistake, and the name says which state it found.
#[must_use]
pub fn resident_generation(core: &Core, replica: ReplicaId) -> Generation {
    match &core.replicas[&replica].state {
        ReplicaState::Resident { generation, .. } => *generation,
        other @ (ReplicaState::Cold
        | ReplicaState::Loading { .. }
        | ReplicaState::Parked { .. }
        | ReplicaState::Asleep { .. }
        | ReplicaState::Waking { .. }
        | ReplicaState::Parking { .. }
        | ReplicaState::Sleeping { .. }
        | ReplicaState::Unloading { .. }
        | ReplicaState::Exiting { .. }
        | ReplicaState::Killing { .. }
        | ReplicaState::Stuck { .. }) => panic!("the engine is {other:?}, not resident"),
    }
}

/// The pids the effects would kill, in order (T12, F11).
pub fn killed(effects: &[Effect]) -> Vec<u32> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Kill { pid } => Some(*pid),
            Effect::Reply(_)
            | Effect::StartOp { .. }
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

/// A start that exited before its READY line, as the actor reports it.
pub fn exited_before_ready() -> Outcome {
    Outcome::EngineDied {
        message: "the engine exited before it was ready".to_string(),
    }
}

/// The `/unload` command of a model: every replica of it, no idle bound (F10).
#[must_use]
pub fn unload_of(model: ModelId) -> Unload {
    Unload {
        model,
        replica: None,
        idle_for: None,
        started_at: None,
    }
}

// ------------------------------------------------ the actor fixtures (12a) ----
//
// The three actor test binaries (`actor.rs`, `actor_supervision.rs`,
// `actor_pid.rs`) drive the router through a `RouterHandle` on tokio's paused
// clock and read the answers off reply waiters. They stood the same two helpers
// up separately; they live here so the watchdog and the passes are one.

/// How long [`settle`] waits before calling a routed reply lost. On the paused
/// clock an answer that comes arrives on the actor's next scheduling pass, and a
/// timer-driven one after the clock auto-advances, both far inside this; a reply
/// the actor never routes leaves nothing to wake the waiter, so the paused clock
/// runs straight to this watchdog and the test fails on `Elapsed` rather than
/// hanging.
pub const ANSWER_WAIT: Duration = Duration::from_secs(60);

/// Drive the runtime a few scheduling passes so every command already in a
/// channel and every spawned effect task runs to its parked state.
pub async fn drive() {
    for _ in 0..16 {
        tokio::task::yield_now().await;
    }
}

/// Await a reply waiter, failing (not hanging) if the actor never answers it.
pub async fn settle(waiter: ReplyWaiter) -> Result<Reply, RouterError> {
    tokio::time::timeout(ANSWER_WAIT, waiter)
        .await
        .unwrap_or_else(|_| panic!("the actor never answered the waiter"))
}

// ---------------------------------------------- the paused-clock reading guards ----
//
// The actor tests that wait on a pid reading share one set of guards against
// tokio's paused-clock auto-advance: the probe's `PID_PROBE_WAIT` bound runs
// on virtual time, and a wait that PARKS while a `spawn_blocking` read is in
// flight lets the clock jump over the bound and the reading lands as the
// unreadable pid. The guards (`readings.rs`) never park while a reading may
// be in flight: a scripted machine that counts its reads in flight, and the
// spin-until-routed waits that ride them. `actor_pid.rs` and
// `ds_holds_fixes.rs` use them.

pub mod readings;
