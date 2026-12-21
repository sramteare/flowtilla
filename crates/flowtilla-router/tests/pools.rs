//! Pools at the Core level (task 5d): a model with several replicas (P1), the
//! pool load as a transaction, the replica a generation turn goes to (P2 - the
//! session key, the prompt prefix, the least in-flight and the generation), the
//! pool's unload and the idle unload of one replica (P3), and the preload that
//! loads a model through the queue (F8).
//!
//! Python: `serve/tests/test_router.py` classes `PoolRouting`, `Preload`,
//! `CoResidentPool` and `CoResidentPoolSlots`, ported without HTTP. A request is
//! an `Event::Join`, its answer the `Reply` effect, "the engine finished loading"
//! an `Event::OpDone` the test sends, the engine's event log (`("start", name)` /
//! `("end", name)`) the `Effect::StartOp` the core emits, and time passes by the
//! driver's clock jump. `Base.chat_later` is `join_generation` below and
//! `Base.queued()` [`queued`], so a test's ORDER of starts, ends and grants is the
//! order of the driver's events.
//!
//! A pool's `/slots` rows across its replicas are `tests/views.rs`'s; the one test
//! here that reads the slots drives the real idle unload of one replica (P3) and
//! reads them after it.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::indexing_slicing,
    clippy::panic,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeSet;
use std::time::Duration;

use flowtilla_router::core::state::{Config, Placement};
use flowtilla_router::core::types::{
    Card, Effect, Event, Join, Load, ModelId, OpId, OpKind, OpResult, Outcome, PlacementId, Preload, ReplicaId,
    ReplicaState, Reply, SessionKey, TurnId, TurnState, Unload, Views,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, registered_model};

/// A pool as `PoolRouting.make_router` and `CoResidentPool.make_router` build it
/// (P1): the model, its replicas in pool order - the primary first - and the
/// engine name each one logs under (`("start", "A replica")`).
struct Pool {
    /// The model the turns, the residents and the queue key on (P1).
    model: ModelId,
    /// Its engines, the primary first.
    replicas: Vec<ReplicaId>,
    /// The name each engine logs under.
    names: Vec<String>,
}

impl Pool {
    /// The primary (P1): `pools[primary][0]`.
    fn primary(&self) -> ReplicaId {
        self.replicas[0]
    }

    /// The replica at `index`, in pool order.
    fn at(&self, index: usize) -> ReplicaId {
        self.replicas[index]
    }
}

/// A pool of `engines.len()` engines, engine `i` on card `i`, none loaded (P1).
fn pool(driver: &mut Driver, name: &str, engines: &[&str]) -> Pool {
    let placed: Vec<(&str, Card)> = engines
        .iter()
        .enumerate()
        .map(|(index, engine)| (*engine, u32::try_from(index).unwrap_or_default()))
        .collect();
    pool_on(driver, name, &placed)
}

/// A pool whose engines stand on the cards named here (P1, S6): `CoResidentPool`
/// puts `A` on 0, 1 and 2 and `B` on 3.
fn pool_on(driver: &mut Driver, name: &str, engines: &[(&str, Card)]) -> Pool {
    let model = driver.core_mut().next_model();
    let mut replicas = Vec::new();
    let mut names = Vec::new();
    for (engine, card) in engines {
        let replica = cold_replica(driver.core_mut(), model, Some(BTreeSet::from([*card])));
        replicas.push(replica);
        names.push((*engine).to_string());
    }
    registered_model(driver.core_mut(), name, model, replicas.clone(), Vec::new());
    // P1: several engines make it a pool, which is what `Router(pools={...})`
    // reads and what `crate::views` reads for the `/slots` gpu mode.
    driver.core_mut().models.get_mut(&model).expect("the model").pool = true;
    Pool { model, replicas, names }
}

/// A session key from its name (T1, P2): the handler hashes one with blake2b into
/// 16 bytes, and the Core only ever compares them.
fn session_key(name: &str) -> SessionKey {
    let bytes = name.as_bytes();
    let mut key = [0u8; 16];
    let take = bytes.len().min(key.len());
    key[..take].copy_from_slice(&bytes[..take]);
    key
}

/// A request that asks for a generation of its own (T7, P2): the handler's
/// `router.join(svc, generation=live is not None, session=..., prefix=...)`,
/// which every chat request is (`serve/handler.py` L351).
fn join_generation(driver: &mut Driver, model: ModelId, session: Option<SessionKey>, prefix: &str) -> TurnId {
    let turn = driver.core_mut().next_turn();
    driver.step(Event::Join(Join {
        turn,
        model,
        holds: true,
        own_generation: true,
        session,
        prefix: prefix.to_string(),
    }));
    turn
}

/// The replica the turn was granted to (T7, P2), or `None` where it is not
/// granted: the Python's `turn.replica`.
fn replica_of(driver: &Driver, turn: TurnId) -> Option<ReplicaId> {
    match &driver.core().turns[&turn].state {
        TurnState::Running { replica, .. } => Some(*replica),
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => None,
    }
}

/// Whether the turn is granted (T7): the Python's `router.wait(turn, 5)` being
/// true, which `PoolRouting.join` asserts.
fn granted(driver: &Driver, turn: TurnId) -> bool {
    match &driver.core().turns[&turn].state {
        TurnState::Running { .. } => true,
        TurnState::Queued { .. } | TurnState::Failed | TurnState::Left => false,
    }
}

/// The models of the queued turns, in queue order (T1): the Python's `queued()`.
fn queued(driver: &Driver) -> Vec<ModelId> {
    let core = driver.core();
    core.queue
        .iter()
        .filter_map(|turn| core.turns.get(turn).map(|entry| entry.model))
        .collect()
}

/// The in-flight count per replica, in pool order (P2 step 5): what
/// `/metrics?model=A` reads as its replica rows and what P2 ranks on.
fn in_flight(driver: &Driver, table: &Pool) -> Vec<u64> {
    table
        .replicas
        .iter()
        .map(|replica| driver.core().in_flight.get(replica).copied().unwrap_or(0))
        .collect()
}

/// The `Reply` effects, in order (T10): the Python's HTTP answer.
fn replies(effects: &[Effect]) -> Vec<Reply> {
    let mut found = Vec::new();
    for effect in effects {
        if let Effect::Reply(reply) = effect {
            found.push(reply.clone());
        }
    }
    found
}

fn starts(effects: &[Effect]) -> Vec<(OpId, ReplicaId, OpKind)> {
    let mut found = Vec::new();
    for effect in effects {
        if let Effect::StartOp { op, replica, kind, .. } = effect {
            found.push((*op, *replica, *kind));
        }
    }
    found
}

fn started_op(driver: &Driver) -> Option<(OpId, OpKind)> {
    let core = driver.core();
    for effect in driver.effects() {
        if let Effect::StartOp { op, kind, .. } = effect {
            if core.ops.contains_key(op) {
                return Some((*op, *kind));
            }
        }
    }
    None
}

/// POST /v1/unload of a whole pool (F10, P3) while a request of it runs: the
/// answer is busy and no engine ends (P3's busy checks).
fn unload_whole_pool_is_busy(driver: &mut Driver, model: ModelId) {
    let effects = driver.step(Event::Unload(Unload {
        model,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert_eq!(
        replies(&effects),
        vec![Reply::Unloaded {
            model,
            result: OpResult::Busy,
        }],
        "a pool with a running request is busy (P3)"
    );
    assert!(starts(&effects).is_empty(), "a busy unload ends no engine");
}

/// The engine's event log as the Python keeps it (`Base.order()`), one
/// `(word, engine name)` per `Effect::StartOp`: a load starts an engine and an
/// ending ends it (S1).
fn order(driver: &Driver, tables: &[&Pool]) -> Vec<(String, String)> {
    let core = driver.core();
    let mut log = Vec::new();
    for effect in driver.effects() {
        let Effect::StartOp { replica, kind, .. } = effect else {
            continue;
        };
        let Some(model) = core.replicas.get(replica).map(|entry| entry.model) else {
            continue;
        };
        let Some(table) = tables.iter().copied().find(|table| table.model == model) else {
            continue;
        };
        let Some(index) = table.replicas.iter().position(|at| at == replica) else {
            continue;
        };
        let Some(word) = engine_word(*kind) else {
            continue;
        };
        log.push((word.to_string(), table.names[index].clone()));
    }
    log
}

/// The word the engine's own log uses for an op; `None` for the kinds no engine
/// log carries.
fn engine_word(kind: OpKind) -> Option<&'static str> {
    match kind {
        OpKind::Load => Some("start"),
        OpKind::Unload => Some("end"),
        OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => None,
    }
}

/// Answer the ops the core has started, one at a time, until `turn` is out of the
/// queue (T13 step 9): a pool's load runs one replica at a time (S1 step 7), so
/// every answer can open the next.
fn settle(driver: &mut Driver, turn: TurnId) -> Vec<Effect> {
    let mut effects = Vec::new();
    for _ in 0..32 {
        if !matches!(driver.core().turns[&turn].state, TurnState::Queued { .. }) {
            break;
        }
        let Some((op, kind)) = started_op(driver) else { break };
        let result = match kind {
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Unload => Ok(OpResult::Done),
            OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => {
                panic!("the pass opened {kind:?}, which no rule of this task answers")
            }
        };
        effects.extend(driver.complete_op(op, result));
    }
    effects
}

/// One chat request end to end (Python: `Base.chat`, minus the HTTP): the join
/// takes its turn, the pass opens the load the model needs, and the turn is
/// granted.
fn chat(driver: &mut Driver, model: ModelId, session: Option<SessionKey>, prefix: &str) -> TurnId {
    let turn = join_generation(driver, model, session, prefix);
    settle(driver, turn);
    turn
}

/// Load `table` and let the request that made it load leave, so the pool stands
/// idle and resident (T12, P1) - the state `PoolRouting`'s affinity tests join
/// into.
fn load(driver: &mut Driver, table: &Pool) {
    let turn = chat(driver, table.model, None, "chat\nload");
    driver.step(Event::Leave(turn));
}

// ------------------------------------------------------------- PoolRouting ----

/// Python: tests/test_router.py::PoolRouting::test_pool_concurrency_and_swap
///
/// adapted: `/v1/models`, `/metrics` and the reply bodies are the HTTP layer's
/// (task 6b); what the Core answers is which replica served each request, that
/// B waits behind A's two, that the pool's unload is busy while one runs, and the
/// ORDER of the loads and the endings.
#[test]
fn pool_concurrency_and_swap() {
    let mut driver = Driver::new(Config::default());
    let a = pool(&mut driver, "A", &["A", "A replica"]);
    let b = pool_on(&mut driver, "B", &[("B", 3)]);

    // `first` takes the pool's load - every replica is claimed (S1 step 3) and
    // loaded one at a time (S1 step 7) - and is granted on the primary (P2 step
    // 1: both are at zero in flight, so the first in pool order wins).
    let first = chat(&mut driver, a.model, None, "chat\nfirst");
    assert_eq!(replica_of(&driver, first), Some(a.primary()));
    // `second` carries a session key the pool has not seen, so there is no
    // preferred replica and the least in-flight one - the one `first` did not take
    // - serves it (P2 step 2).
    let second = join_generation(&mut driver, a.model, Some(session_key("independent-chat")), "");
    assert_eq!(replica_of(&driver, second), Some(a.at(1)));
    // Both replicas are up and one request runs on each (P2 step 5), which is what
    // `/metrics?model=A` reads as its two replica rows.
    assert_eq!(in_flight(&driver, &a), vec![1, 1]);
    // B waits behind A's two running requests (T3, S3).
    let other = join_generation(&mut driver, b.model, None, "chat\nother");
    assert_eq!(queued(&driver), vec![b.model]);
    // P3's busy check: a request running on the pool holds its unload.
    unload_whole_pool_is_busy(&mut driver, a.model);
    // `first` ends; B still waits, because `second` runs (T11, T13 step 7).
    driver.step(Event::Leave(first));
    assert_eq!(queued(&driver), vec![b.model]);
    // `second` ends, and only then does the swap to B start.
    driver.step(Event::Leave(second));
    settle(&mut driver, other);
    assert!(granted(&driver, other), "B is served once A's requests are out");
    // The swap ends both of A's replicas before it starts B (S1 step 5, P1).
    assert_eq!(
        order(&driver, &[&a, &b]),
        vec![
            ("start".to_string(), "A".to_string()),
            ("start".to_string(), "A replica".to_string()),
            ("end".to_string(), "A".to_string()),
            ("end".to_string(), "A replica".to_string()),
            ("start".to_string(), "B".to_string()),
        ]
    );
    // and the pool that served the two requests left `residents` (P3's finally).
    assert!(!driver.core().residents.contains(&a.model));
    assert_eq!(driver.core().current, Some(b.model));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::PoolRouting::test_session_follows_last_replica_until_load_gap_is_two
#[test]
fn session_follows_last_replica_until_load_gap_is_two() {
    let mut driver = Driver::new(Config::default());
    let a = pool(&mut driver, "A", &["A", "A replica"]);
    load(&mut driver, &a);
    let key = session_key("conversation");

    // No session and no prefix: the least in-flight replica, first in pool order on
    // ties, which is the primary (P2 step 1).
    let busy = join_generation(&mut driver, a.model, None, "");
    assert_eq!(replica_of(&driver, busy), Some(a.primary()));
    // The session is new, so there is no preferred replica and the least in-flight
    // one - the replica - takes it (P2 step 2).
    let first = join_generation(&mut driver, a.model, Some(key), "");
    assert_eq!(replica_of(&driver, first), Some(a.at(1)));
    driver.step(Event::Leave(busy));
    // The session's replica has one extra request, which is within the gap of two
    // (P2 step 3).
    let second = join_generation(&mut driver, a.model, Some(key), "");
    assert_eq!(replica_of(&driver, second), Some(a.at(1)));
    // Two extra requests are not, so the session spills to the least loaded one.
    let spill = join_generation(&mut driver, a.model, Some(key), "");
    assert_eq!(replica_of(&driver, spill), Some(a.primary()));
    for turn in [first, second, spill] {
        driver.step(Event::Leave(turn));
    }
    // The session followed the last replica the spill went to, which is the primary
    // (P2 step 4: `sessions[key] = turn.replica` on every turn of the session).
    let followup = join_generation(&mut driver, a.model, Some(key), "");
    assert_eq!(replica_of(&driver, followup), Some(a.primary()));
    driver.step(Event::Leave(followup));
    assert_eq!(in_flight(&driver, &a), vec![0, 0]);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::PoolRouting::test_anonymous_followup_uses_longest_prompt_prefix
#[test]
fn anonymous_followup_uses_longest_prompt_prefix() {
    let mut driver = Driver::new(Config::default());
    let a = pool(&mut driver, "A", &["A", "A replica"]);
    load(&mut driver, &a);
    let shared = "System prompt shared by multiple conversations. ";

    let join = |driver: &mut Driver, prefix: &str| join_generation(driver, a.model, None, prefix);

    // No prefix is remembered yet, so the least in-flight one takes each in turn.
    let other = join(&mut driver, &(shared.to_string() + "Explain the surface of Venus."));
    assert_eq!(replica_of(&driver, other), Some(a.primary()));
    let busy = join(&mut driver, "Unrelated question about an operating system.");
    // Equal pressure still prefers the replica that is less loaded (P2 step 2).
    assert_eq!(replica_of(&driver, busy), Some(a.at(1)));
    let more = join(&mut driver, "What is the average depth of the Pacific?");
    assert_eq!(replica_of(&driver, more), Some(a.primary()));
    let first = join(&mut driver, &(shared.to_string() + "Explain the rings of Saturn."));
    // Equal pressure still prefers the replica that has the shared prefix.
    assert_eq!(replica_of(&driver, first), Some(a.primary()));
    for turn in [other, busy, more, first] {
        driver.step(Event::Leave(turn));
    }
    // Two in flight on the primary are enough to spill to the other card (P2
    // step 3): the seed's prefix matches the primary's, but the gap is two.
    let other = join(&mut driver, "Independent question about coral reefs.");
    let first = join(&mut driver, &(shared.to_string() + "Explain the rings of Saturn."));
    let seed = join(
        &mut driver,
        &(shared.to_string() + "Explain the rings of Saturn. How old are they?"),
    );
    assert_eq!(replica_of(&driver, seed), Some(a.at(1)));
    for turn in [other, first, seed] {
        driver.step(Event::Leave(turn));
    }
    // The followup shares the seed's prefix with the replica that holds it.
    let followup = join(
        &mut driver,
        &(shared.to_string() + "Explain the rings of Saturn. How old are they? How do we know?"),
    );
    assert_eq!(replica_of(&driver, followup), Some(a.at(1)));
    driver.step(Event::Leave(followup));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::PoolRouting::test_partial_load_is_released_and_retried
///
/// adapted: the Python's 503 body and `engine.alive()` are the HTTP and engine
/// layers'; at Core level a released replica is one whose engine ended (S1's
/// exception path) and the 503 is the failed turn F1's batch carries.
#[test]
fn partial_load_is_released_and_retried() {
    let mut driver = Driver::new(Config::default());
    let a = pool(&mut driver, "A", &["A", "A replica"]);

    // The request opens the pool's load: both replicas are claimed (S1 step 3) and
    // the primary's weights load ends well.
    let turn = join_generation(&mut driver, a.model, None, "");
    let (first, _) = started_op(&driver).expect("the primary's load starts");
    driver.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
    // The replica's start fails, so S1's exception path ends the replica that did
    // load - one op each, bounded by their own deadlines - and the swap stays
    // `Failing` until the last of them answers.
    let (second, _) = started_op(&driver).expect("the replica's load starts");
    driver.complete_op(
        second,
        Err(Outcome::EngineDied {
            message: "replica failed".to_string(),
        }),
    );
    let (cleanup, kind) = started_op(&driver).expect("the loaded replica is ended");
    assert_eq!(kind, OpKind::Unload, "a released replica is ended");
    driver.complete_op(cleanup, Ok(OpResult::Done));
    // F1's transaction runs once the cleanup is done: the batch is failed with the
    // model-naming error and nothing of the pool is resident.
    assert!(
        matches!(driver.core().turns[&turn].state, TurnState::Failed),
        "the waiting request gets the error"
    );
    assert!(!driver.core().residents.contains(&a.model));
    assert!(driver.core().swap.is_none());
    assert_eq!(
        driver.core().errors.get(&a.model).map(String::as_str),
        Some("replica failed"),
        "F3: the raw failure stands on the model"
    );
    // The retry loads the whole pool and serves the request.
    let again = join_generation(&mut driver, a.model, None, "");
    settle(&mut driver, again);
    assert!(granted(&driver, again), "the retried request is served");
    assert_eq!(replica_of(&driver, again), Some(a.primary()));
    assert!(driver.core().residents.contains(&a.model));
    // The unload answers and ends every replica (P3), leaving nothing loaded.
    driver.step(Event::Leave(again));
    let effects = driver.step(Event::Unload(Unload {
        model: a.model,
        replica: None,
        idle_for: None,
        started_at: None,
    }));
    assert!(
        replies(&effects).contains(&Reply::Unloaded {
            model: a.model,
            result: OpResult::Done,
        }),
        "the pool's unload is accepted"
    );
    for (op, _, _) in starts(&effects) {
        driver.complete_op(op, Ok(OpResult::Done));
    }
    assert!(driver.core().residents.is_empty(), "every replica is down");
    driver.assert_invariants();
}

/// adapted: T7's "non-generation pool turns keep `replica = svc` (the primary)"
/// has no Python test of its own; this pins it, and with it that `in_flight`
/// counts the generation turns only (P2 step 5, T11).
#[test]
fn a_turn_with_no_generation_of_its_own_keeps_the_primary() {
    let mut driver = Driver::new(Config::default());
    let a = pool(&mut driver, "A", &["A", "A replica"]);
    load(&mut driver, &a);

    // A generation turn of a pool takes the replica P2 picks, and with both at
    // zero in flight that is the primary (P2 step 1).
    let generation = join_generation(&mut driver, a.model, None, "");
    assert_eq!(replica_of(&driver, generation), Some(a.primary()));
    // The primary is now the one in flight, so a turn that asks for no generation
    // of its own would spill to the replica if P2 applied to it: T7 keeps it on
    // the primary, and P2 step 5 counts no generation for it.
    let plain = driver.join(a.model);
    assert!(granted(&driver, plain));
    assert_eq!(replica_of(&driver, plain), Some(a.primary()));
    assert_eq!(in_flight(&driver, &a), vec![1, 0], "it counts no generation");
    driver.step(Event::Leave(generation));
    driver.step(Event::Leave(plain));
    assert_eq!(in_flight(&driver, &a), vec![0, 0], "the grant's counter goes back");
    driver.assert_invariants();
}

/// A pool of two placements in one group (R1.5), one card each: the group the
/// R1.6 round-robin pointer is keyed by.
fn grouped(driver: &mut Driver, table: &Pool, cards: &[Card]) -> Vec<PlacementId> {
    let mut placements = Vec::new();
    for card in cards {
        let placement = driver.core_mut().next_placement();
        driver.core_mut().placements.insert(
            placement,
            Placement {
                cards: Some(BTreeSet::from([*card])),
                gpu_mode: None,
                group: 0,
            },
        );
        placements.push(placement);
    }
    // `pool_on` registers the model with no placements of its own, so these are
    // its whole list (R1.7).
    driver
        .core_mut()
        .models
        .get_mut(&table.model)
        .expect("the model")
        .placements
        .extend(placements.iter().copied());
    placements
}

/// The `Load` op the core started and that is still unanswered (design.md §4.1).
fn open_load(driver: &Driver) -> Option<(OpId, OpKind)> {
    let core = driver.core();
    for effect in driver.effects() {
        if let Effect::StartOp { op, kind, .. } = effect {
            if *kind == OpKind::Load && core.ops.contains_key(op) {
                return Some((*op, *kind));
            }
        }
    }
    None
}

/// Python: adapted: rule R1.6 (`_round_up`) over P1 - the round-robin pointer
/// moves **once per model load**, not once per replica answer. A pool's replicas
/// load through one swap (S1 step 7) and `_round_up` rides the worker's success
/// path (T13 step 9) and `Router.load`'s (F9), each of which runs once for the
/// whole model; R1.6 moves the pointer only after a *successful* load, so a pool
/// whose last replica failed has no successful model load and moves it nothing.
#[test]
fn a_partial_pool_load_moves_the_pointer_nothing() {
    let mut driver = Driver::new(Config::default());
    let a = pool_on(&mut driver, "A", &[("A", 0), ("A replica", 1)]);
    let placements = grouped(&mut driver, &a, &[0, 1]);

    let turn = join_generation(&mut driver, a.model, None, "");
    let (first, _) = started_op(&driver).expect("the primary's load starts");
    driver.complete_op(first, Ok(OpResult::Loaded { measured_mib: None }));
    let (second, _) = started_op(&driver).expect("the replica's load starts");
    driver.complete_op(
        second,
        Err(Outcome::EngineDied {
            message: "replica failed".to_string(),
        }),
    );
    let (cleanup, _) = started_op(&driver).expect("the loaded replica is ended");
    driver.complete_op(cleanup, Ok(OpResult::Done));
    assert!(
        matches!(driver.core().turns[&turn].state, TurnState::Failed),
        "F1 ran once the cleanup answered"
    );
    assert!(
        driver.core().round.is_empty(),
        "R1.6: the pointer moved per replica answer, and the model's load failed: {:?}",
        driver.core().round
    );
    assert_eq!(placements.len(), 2);
    driver.assert_invariants();
}

/// Python: adapted: rule R1.6 over P1, the successful half - a whole pool load
/// moves the pointer once, past the placement the pool loaded on.
#[test]
fn the_pointer_moves_once_for_a_whole_pool_load() {
    let mut driver = Driver::new(Config::default());
    let a = pool_on(&mut driver, "A", &[("A", 0), ("A replica", 1)]);
    let placements = grouped(&mut driver, &a, &[0, 1]);

    driver.join(a.model);
    // One swap, and every replica of the pool loads through it (S1 step 7, P1).
    for index in 0..a.replicas.len() {
        let (op, _) = open_load(&driver).unwrap_or_else(|| panic!("replica {index} of the pool never loaded"));
        driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    }
    assert_eq!(driver.core().residents, vec![a.model], "the pool loaded as a whole");

    let standing = driver.core().models[&a.model].active.expect("the model was placed");
    let index = placements
        .iter()
        .position(|one| *one == standing)
        .expect("it is one of the group");
    assert_eq!(
        driver.core().round.get(&(a.model, 0)),
        Some(&((index + 1) % placements.len())),
        "the pointer moved once past the placement the pool loaded on"
    );
    driver.assert_invariants();
}

// ------------------------------------------------------------------ Preload ----

/// Python: tests/test_router.py::Preload::test_the_first_entry_loads_through_the_queue
///
/// adapted: the Python's `queued() == ["A"]` counts the request's own turn; F8
/// queues the preload's turn as well, so at Core level the queue carries A twice
/// until the load ends and the batch (T8) serves both - and since Q11(b) the
/// served preload turn ends with its grant and counts as left.
#[test]
fn the_first_entry_loads_through_the_queue() {
    let mut driver = Driver::new(Config::default());
    let a = pool(&mut driver, "A", &["A"]);

    // The preload queues a turn of its own and the worker's pass opens the load
    // through the queue (F8): one engine starts and nothing is granted yet.
    let preload = driver.core_mut().next_turn();
    let effects = driver.step(Event::Preload(Preload {
        turn: preload,
        model: a.model,
    }));
    assert_eq!(
        replies(&effects),
        vec![Reply::Preloaded { model: a.model }],
        "the preload is answered with the turn it queued"
    );
    let (op, kind) = started_op(&driver).expect("the preload opens the load");
    assert_eq!(kind, OpKind::Load);
    // A request for the same model that arrives during the load queues behind it
    // (F8: "a request for the same model queued during the load is granted with
    // the batch").
    let later = join_generation(&mut driver, a.model, None, "chat\nlater");
    assert_eq!(queued(&driver), vec![a.model, a.model]);
    assert!(!granted(&driver, later), "the load is held until it ends");
    // The load ends: the batch serves the preload turn and the request together
    // (T8), and since Q11(b) the served preload turn ENDS with its grant - it
    // counts as left, standing `Running` nowhere.
    driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(granted(&driver, later), "the request goes with the batch");
    assert!(
        !granted(&driver, preload),
        "the served preload turn does not stay running (Q11(b))"
    );
    assert_eq!(
        driver.core().turns.get(&preload).map(|entry| entry.state.clone()),
        Some(TurnState::Left),
        "the batch's grant ends the preload turn on the spot (Q11(b))"
    );
    // The request that leaves leaves the total at zero: the ended preload
    // counted nothing.
    driver.step(Event::Leave(later));
    assert_eq!(driver.core().running, 0, "the ended preload counted nothing");
    // One engine started and none ended: the preload loaded through the queue.
    assert_eq!(order(&driver, &[&a]), vec![("start".to_string(), "A".to_string())]);
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Preload::test_the_first_entry_loads_through_the_queue
///
/// adapted: F8's "once granted it holds nothing" - the preload's whole answer is
/// the `Reply::Preloaded` its command took, and the batch that serves it (T8)
/// answers no second `Reply::Granted` for it. A request turn of the same batch is
/// granted and answered; the preload is served and ENDED by that grant, standing
/// `Left` (Q11(b)).
#[test]
fn a_preload_turn_is_answered_once() {
    let mut driver = Driver::new(Config::default());
    let a = pool(&mut driver, "A", &["A"]);

    let preload = driver.core_mut().next_turn();
    let queued = driver.step(Event::Preload(Preload {
        turn: preload,
        model: a.model,
    }));
    assert_eq!(
        replies(&queued),
        vec![Reply::Preloaded { model: a.model }],
        "the preload's own answer is the one its command took"
    );
    let (op, _) = started_op(&driver).expect("the preload opens the load");
    let later = join_generation(&mut driver, a.model, None, "chat\nlater");

    let served = replies(&driver.complete_op(op, Ok(OpResult::Loaded { measured_mib: None })));
    // The batch serves the preload turn and ends it on the spot (Q11(b)): the
    // turn stands `Left` once the batch pass is over.
    assert!(
        !granted(&driver, preload),
        "the served preload turn does not stay running (Q11(b))"
    );
    assert_eq!(
        driver.core().turns.get(&preload).map(|entry| entry.state.clone()),
        Some(TurnState::Left),
        "the batch's grant ends the preload turn (Q11(b))"
    );
    assert!(
        !served.contains(&Reply::Granted {
            turn: preload,
            replica: a.primary()
        }),
        "F8: a preload is answered once, by its own `Preloaded`: {served:?}"
    );
    assert_eq!(
        served
            .iter()
            .filter(|reply| matches!(reply, Reply::Preloaded { .. }))
            .count(),
        0,
        "the whole turn is answered by exactly one `Preloaded`, the command's: {served:?}"
    );
    assert!(
        served.contains(&Reply::Granted {
            turn: later,
            replica: a.primary()
        }),
        "the request of the same batch is granted and answered: {served:?}"
    );
    assert_eq!(
        driver.core().running_by.get(&a.model).copied().unwrap_or(0),
        1,
        "the ended preload counts nothing, and the request does"
    );
    driver.assert_invariants();
}

/// Python: tests/test_router.py::Preload::test_a_failed_preload_leaves_the_server_up
///
/// adapted: the Python's `status.value == "failed"` is the `/v1/models` row (task
/// 6b). Its `boot_error is None` is `Service.boot_error`, which only
/// `Service.ensure_loaded` sets - and a preload goes through the queue and the
/// worker (F8), not through `ensure_loaded` - so no boot error is kept for it
/// (M-C2 item 3d). What is ported is F4's failed batch, F3's raw failure and the
/// server going on.
#[test]
fn a_failed_preload_leaves_the_server_up() {
    let mut driver = Driver::new(Config::default());
    let a = pool(&mut driver, "A", &["A"]);
    let b = pool_on(&mut driver, "B", &[("B", 3)]);

    let preload = driver.core_mut().next_turn();
    driver.step(Event::Preload(Preload {
        turn: preload,
        model: a.model,
    }));
    let (op, _) = started_op(&driver).expect("the preload opens the load");
    driver.complete_op(
        op,
        Err(Outcome::EngineDied {
            message: "boom".to_string(),
        }),
    );
    // F4: the preload's own turn is failed with the model-naming error, and F3
    // stands the raw failure on the model.
    assert!(matches!(driver.core().turns[&preload].state, TurnState::Failed));
    assert_eq!(
        driver.core().errors.get(&a.model).map(String::as_str),
        Some("boom"),
        "F3: the raw failure stands on the model"
    );
    assert!(
        driver.core().boot_error.is_empty(),
        "F8: a preload is a worker head, and `Service.boot_error` is \
         `ensure_loaded`'s alone (`/v1/load`): {:?}",
        driver.core().boot_error
    );
    assert!(!driver.core().residents.contains(&a.model));
    // The server goes on: another model loads and serves.
    let turn = chat(&mut driver, b.model, None, "chat\nB");
    assert!(granted(&driver, turn), "the next model is served");
    assert_eq!(driver.core().current, Some(b.model));
    driver.assert_invariants();
}

// ---------------------------------------------------------- CoResidentPool ----

/// The `CoResidentPool.make_router` table: a pool of three replicas on cards 0, 1
/// and 2 beside `B` on card 3, with the option on.
fn co_resident_table() -> (Driver, Pool, Pool) {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let a = pool_on(&mut driver, "A", &[("A", 0), ("A replica", 1), ("A replica two", 2)]);
    let b = pool_on(&mut driver, "B", &[("B", 3)]);
    (driver, a, b)
}

/// Python: tests/test_router.py::CoResidentPool::test_unload_of_a_pool_with_a_running_request_is_busy
#[test]
fn unload_of_a_pool_with_a_running_request_is_busy() {
    let (mut driver, a, b) = co_resident_table();
    let first = chat(&mut driver, a.model, None, "chat\nA");
    driver.step(Event::Leave(first));
    let second = chat(&mut driver, b.model, None, "chat\nB");
    assert_eq!(driver.core().current, Some(b.model), "B loaded beside A (T14)");
    driver.step(Event::Leave(second));

    // A request running on the primary holds the pool's unload (P3).
    let held = join_generation(&mut driver, a.model, None, "chat\nrun");
    assert_eq!(replica_of(&driver, held), Some(a.primary()));
    unload_whole_pool_is_busy(&mut driver, a.model);
    assert!(
        order(&driver, &[&a, &b]).iter().all(|(word, _)| word == "start"),
        "no engine ended for a busy unload"
    );
    driver.step(Event::Leave(held));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentPool::test_an_idle_resident_pool_unloads_while_another_model_is_current
#[test]
fn an_idle_resident_pool_unloads_while_another_model_is_current() {
    let (mut driver, a, b) = co_resident_table();
    let first = chat(&mut driver, a.model, None, "chat\nA");
    driver.step(Event::Leave(first));
    let second = chat(&mut driver, b.model, None, "chat\nB");
    assert_eq!(driver.core().current, Some(b.model));
    driver.step(Event::Leave(second));

    // P3 step 1: an idle unload names one replica, so only that one is ended.
    let effects = driver.step(Event::Unload(Unload {
        model: a.model,
        replica: Some(a.primary()),
        idle_for: Some(Duration::ZERO),
        started_at: None,
    }));
    assert!(
        replies(&effects).contains(&Reply::Unloaded {
            model: a.model,
            result: OpResult::Done,
        }),
        "the idle unload of one replica is accepted"
    );
    let opened = starts(&effects);
    assert_eq!(opened.len(), 1, "an idle unload ends one replica (P3)");
    assert_eq!(opened[0].1, a.primary());
    for (op, _, _) in opened {
        driver.complete_op(op, Ok(OpResult::Done));
    }
    // P3's finally: an idle unload of one replica never removes the primary from
    // `residents`, and `current` stays with B.
    assert!(driver.core().residents.contains(&a.model));
    assert_eq!(driver.core().current, Some(b.model));
    // and B still answers.
    let again = chat(&mut driver, b.model, None, "chat\nB");
    assert!(granted(&driver, again));
    driver.assert_invariants();
}

/// The review's HIGH 1 (logs/review.md): an idle unload of ONE replica of a pool
/// ends one ending and leaves the rest of the pool resident (P3), so the ending
/// that answers is not the pool's last. The claim the command took is over once
/// **no ending of it is left** - Python's `_unload_pool` clears `_unloading` in
/// its `finally` whatever the replicas answered (`serve/router.py` L900-912) -
/// and not when every replica is down, which an idle unload of one replica never
/// reaches. Left set, `core.unloading` wedges the worker pass (T13 step 4) and
/// every later unload answers `Busy`.
#[test]
fn an_idle_unload_of_one_replica_leaves_no_claim_behind() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let a = pool_on(&mut driver, "A", &[("A", 0), ("A replica", 1)]);
    let c = pool_on(&mut driver, "C", &[("C", 2)]);
    load(&mut driver, &a);

    let effects = driver.step(Event::Unload(Unload {
        model: a.model,
        replica: Some(a.primary()),
        idle_for: Some(Duration::ZERO),
        started_at: None,
    }));
    assert_eq!(starts(&effects).len(), 1, "an idle unload ends one replica (P3)");
    for (op, _, _) in starts(&effects) {
        driver.complete_op(op, Ok(OpResult::Done));
    }
    // The pool is still a resident: one replica of it serves (P3's finally).
    assert!(driver.core().residents.contains(&a.model));
    // ... but no ending of the claim is left, so the claim goes with it.
    assert!(
        driver.core().unloading.is_none(),
        "no ending is left for the claim, so the claim goes (P3's finally, serve/router.py L900-912)"
    );
    // A request for a model that is not current is served, not queued behind a
    // claim nobody holds any more.
    let turn = chat(&mut driver, c.model, None, "chat\nC");
    assert!(
        granted(&driver, turn),
        "the worker pass runs again after the idle unload"
    );
    driver.assert_invariants();
}

/// The op the core is still waiting on among the effects since `mark`, as
/// `(op, kind, replica)`: the Python's `pending`, which the parking rig reads to
/// carry a swap to its answer.
fn pending_op(driver: &Driver, mark: usize) -> Option<(OpId, OpKind, ReplicaId)> {
    let core = driver.core();
    driver.effects_since(mark).iter().find_map(|effect| match effect {
        Effect::StartOp { op, replica, kind, .. } => core.ops.get(op).map(|_| (*op, *kind, *replica)),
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
}

/// The review's MEDIUM 3 (logs/review.md): F9's `/v1/load` of a pool is answered
/// when the whole pool has loaded, not when its first replica does. Python's
/// `Router.load` (`serve/router.py` L515-526) calls `load()` on **every** replica
/// of the service before it returns, so the 200 the handler carries is the last
/// replica's. Answered on the first one, the client sees 200 while the pool's
/// second engine is still `Loading` and the swap is still in flight.
#[test]
fn a_pool_load_command_is_answered_only_when_the_whole_pool_has_loaded() {
    let mut driver = Driver::new(Config::default());
    let a = pool_on(&mut driver, "A", &[("A", 0), ("A replica", 1)]);
    let b = pool_on(&mut driver, "B", &[("B", 2)]);
    load(&mut driver, &b);

    let mark = driver.mark();
    let load_turn = driver.core_mut().next_turn();
    driver.step(Event::Load(Load {
        turn: load_turn,
        model: a.model,
    }));
    // The swap ends B and starts A one replica at a time (S1 step 7); the command's
    // turn waits for the last of them.
    let mut answered_with: Option<usize> = None;
    for _ in 0..16 {
        let Some((op, kind, _)) = pending_op(&driver, mark) else {
            break;
        };
        let result = match kind {
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Unload | OpKind::Park | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => Ok(OpResult::Done),
        };
        let effects = driver.complete_op(op, result);
        let answered = effects
            .iter()
            .any(|effect| matches!(effect, Effect::Reply(Reply::Turn { turn }) if *turn == load_turn));
        if answered {
            answered_with = Some(
                a.replicas
                    .iter()
                    .filter(|replica| {
                        matches!(
                            driver.core().replicas.get(replica).map(|entry| &entry.state),
                            Some(ReplicaState::Resident { .. })
                        )
                    })
                    .count(),
            );
            break;
        }
    }
    assert_eq!(
        answered_with,
        Some(2),
        "the /v1/load of a pool is answered once the whole pool has loaded (P1, serve/router.py L515-526)"
    );
    assert!(
        !matches!(
            driver.core().turns.get(&load_turn).map(|entry| &entry.state),
            Some(TurnState::Queued { .. })
        ),
        "the answered turn has left"
    );
    driver.assert_invariants();
}

/// The review's HIGH 2 (logs/review.md): with the model cache on a swap parks an
/// old instead of ending it (S7), and a pool's old is **every** one of its
/// replicas (P1). Python's `_swap` parks every replica of the old before the old
/// leaves `residents` (`serve/router.py` L1478-1488: `for replica in
/// self.replicas_for(old): ... self._park(replica)`, then
/// `self.residents.remove(old)`), so the old is out only when every one of its
/// replicas is parked or down - not when its first one is. Read off the first
/// replica alone, the old left `residents` with its second still `Resident` (the
/// invariant `OrphanResident`) and B loaded over a card A still ran on.
#[test]
fn a_pool_old_is_parked_on_every_replica_before_it_leaves_residents() {
    let mut driver = Driver::new(Config {
        cache_mib: 40 * 1024,
        ..Config::default()
    });
    let a = pool_on(&mut driver, "A", &[("A", 0), ("A replica", 1)]);
    let b = pool_on(&mut driver, "B", &[("B", 2)]);
    load(&mut driver, &a);

    let mark = driver.mark();
    let turn = join_generation(&mut driver, b.model, None, "chat\nB");
    // S7: the swap opens by parking the old's first engine.
    let (first_park, kind, replica) = pending_op(&driver, mark).expect("the swap parks the old");
    assert_eq!(kind, OpKind::Park, "the old is parked, not ended (S7)");
    assert_eq!(replica, a.primary());
    driver.complete_op(first_park, Ok(OpResult::Parked { held_mib: 1000 }));
    // P1: the old is a pool, so its second replica is parked next - the old has
    // not left `residents` and B has not started loading over the replica that is
    // still up.
    let (second_park, kind, replica) = pending_op(&driver, mark).expect("the old's second replica is parked too");
    assert_eq!(kind, OpKind::Park, "P1: a swap parks every replica of the old");
    assert_eq!(replica, a.at(1));
    assert!(
        driver.core().residents.contains(&a.model),
        "the old leaves `residents` only when every one of its replicas is out"
    );
    driver.complete_op(second_park, Ok(OpResult::Parked { held_mib: 1000 }));
    // Now the old is out and B loads.
    let (load_op, kind, replica) = pending_op(&driver, mark).expect("B loads once every replica of the old is out");
    assert_eq!(kind, OpKind::Load);
    assert_eq!(replica, b.primary());
    driver.complete_op(load_op, Ok(OpResult::Loaded { measured_mib: None }));
    assert!(granted(&driver, turn), "B serves the request that made it load");
    assert!(!driver.core().residents.contains(&a.model));
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentPool::test_a_load_that_cannot_end_its_replicas_keeps_the_new_model_once
#[test]
fn a_load_that_cannot_end_its_replicas_keeps_the_new_model_once() {
    let (mut driver, a, b) = co_resident_table();
    let first = chat(&mut driver, b.model, None, "chat\nB");
    assert_eq!(driver.core().current, Some(b.model));
    driver.step(Event::Leave(first));

    // The pool's third replica fails while the two before it are up (S1 step 7).
    let turn = join_generation(&mut driver, a.model, None, "chat\nA");
    let (first_load, _) = started_op(&driver).expect("the first replica loads");
    driver.complete_op(first_load, Ok(OpResult::Loaded { measured_mib: None }));
    let (second_load, _) = started_op(&driver).expect("the second replica loads");
    driver.complete_op(second_load, Ok(OpResult::Loaded { measured_mib: None }));
    let (third_load, _) = started_op(&driver).expect("the third replica loads");
    driver.complete_op(
        third_load,
        Err(Outcome::EngineDied {
            message: "boom".to_string(),
        }),
    );
    // S1's exception path ends the replicas that loaded, one op each.
    let (first_end, kind) = started_op(&driver).expect("the loaded replica is ended");
    assert_eq!(kind, OpKind::Unload);
    driver.complete_op(
        first_end,
        Err(Outcome::EngineStuck {
            message: "still releasing".to_string(),
        }),
    );
    let (second_end, _) = started_op(&driver).expect("the other loaded replica is ended");
    driver.complete_op(
        second_end,
        Err(Outcome::EngineStuck {
            message: "still releasing".to_string(),
        }),
    );
    // Neither could be ended, so the model may still run: it is kept counted once,
    // at the end of `residents`, and made `current`.
    assert_eq!(
        driver
            .core()
            .residents
            .iter()
            .filter(|model| **model == a.model)
            .count(),
        1,
        "the new model is kept once"
    );
    assert_eq!(driver.core().current, Some(a.model));
    // F1's transaction ran once the last cleanup answered.
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Failed));
    assert!(driver.core().swap.is_none());
    driver.assert_invariants();
}

/// Python: tests/test_router.py::CoResidentPool::test_a_load_that_cannot_end_its_replicas_keeps_the_new_model_once
///
/// adapted: the same transaction with the other half of S1's exception path's
/// answers - the cleanup of a replica that loaded answers `Busy` (or
/// `Unsupported`) instead of raising. The engine could not be ended, so the
/// Python leaves it loaded: the replica stays a resident one and the model is kept
/// counted once at the end of `residents` and made `current`, exactly as where the
/// ending raised. The swap's own error is what F1 fails the batch with, there being
/// no error of the cleanup's to carry.
#[test]
fn a_cleanup_answering_busy_leaves_the_replica_loaded() {
    let mut driver = Driver::new(Config::default());
    let a = pool_on(&mut driver, "A", &[("A", 0), ("A replica", 1)]);

    let turn = join_generation(&mut driver, a.model, None, "chat\nA");
    let (first_load, _) = started_op(&driver).expect("the primary's load starts");
    driver.complete_op(first_load, Ok(OpResult::Loaded { measured_mib: None }));
    let (second_load, _) = started_op(&driver).expect("the replica's load starts");
    driver.complete_op(
        second_load,
        Err(Outcome::EngineDied {
            message: "boom".to_string(),
        }),
    );
    // S1's exception path ends the replica that loaded, and its ending answers
    // "busy": the engine could not be ended.
    let (cleanup, kind) = started_op(&driver).expect("the loaded replica is ended");
    assert_eq!(kind, OpKind::Unload);
    driver.complete_op(cleanup, Ok(OpResult::Busy));

    assert!(
        matches!(
            driver.core().replicas[&a.primary()].state,
            ReplicaState::Resident { .. }
        ),
        "a cleanup that answered busy left the engine loaded, not down: {:?}",
        driver.core().replicas[&a.primary()].state
    );
    assert_eq!(
        driver
            .core()
            .residents
            .iter()
            .filter(|model| **model == a.model)
            .count(),
        1,
        "the model is kept counted once, at the end of `residents`"
    );
    assert_eq!(driver.core().current, Some(a.model), "and it may still run");
    // F1's transaction ran once the cleanup answered, with the swap's own error.
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Failed));
    assert_eq!(
        driver.core().errors.get(&a.model).map(String::as_str),
        Some("boom"),
        "F3: the raw failure stands on the model"
    );
    assert!(driver.core().swap.is_none());
    driver.assert_invariants();
}

/// Round 3 item 2's kills assertion for `a_cleanup_answering_busy_leaves_the_replica_loaded`
/// (probe `zz_cleanup_busy_kills`): the same busy cleanup, but the kept engine
/// carries a pid, so a kill would be observable. The cleanup's one owner must not
/// end the placement or kill the replica it just kept `Resident` and `current` -
/// the load's own failure already ran the release before the cleanup opened, and
/// running it again would kill every pid of the model.
#[test]
fn a_cleanup_answering_busy_kills_nothing() {
    let mut driver = Driver::new(Config::default());
    let a = pool_on(&mut driver, "A", &[("A", 0), ("A replica", 1)]);

    let turn = join_generation(&mut driver, a.model, None, "chat\nA");
    let (first_load, _) = started_op(&driver).expect("the primary's load starts");
    driver.complete_op(first_load, Ok(OpResult::Loaded { measured_mib: None }));
    let (second_load, _) = started_op(&driver).expect("the replica's load starts");
    driver.complete_op(
        second_load,
        Err(Outcome::EngineDied {
            message: "boom".to_string(),
        }),
    );
    // S1's exception path ends the replica that loaded; give its engine a pid so
    // a kill would be observable, then answer the ending "busy".
    let (cleanup, kind) = started_op(&driver).expect("the loaded replica is ended");
    assert_eq!(kind, OpKind::Unload);
    let p = a.primary();
    if let Some(e) = driver.core_mut().replicas.get_mut(&p) {
        if let ReplicaState::Unloading { pid, .. } = &mut e.state {
            *pid = Some(7777);
        }
    }
    let answered = driver.complete_op(cleanup, Ok(OpResult::Busy));

    let kills: Vec<u32> = answered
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
        .collect();
    assert!(
        kills.is_empty(),
        "the cleanup that answered busy kills no engine, the kept one included: {kills:?}"
    );
    assert!(
        matches!(
            driver.core().replicas[&p].state,
            ReplicaState::Resident { pid, .. } if pid == Some(7777)
        ),
        "the kept replica stays Resident on its engine: {:?}",
        driver.core().replicas[&p].state
    );
    assert!(matches!(driver.core().turns[&turn].state, TurnState::Failed));
    driver.assert_invariants();
}

// ------------------------------------------------------ CoResidentPoolSlots ----

/// Python: tests/test_router.py::CoResidentPoolSlots::test_a_pool_stays_in_slots_while_its_primary_was_idle_unloaded
///
/// adapted: the view's own port stands the state up by hand (`tests/views.rs`);
/// this one drives the real idle unload of one replica (P3) and reads the slots
/// after it, so a pool's replicas are listed across the ones that are still up.
#[test]
fn slots_of_a_pool_list_the_replicas_that_are_still_up() {
    let (mut driver, a, b) = co_resident_table();
    load(&mut driver, &a);
    let turn = chat(&mut driver, b.model, None, "chat\nB");
    driver.step(Event::Leave(turn));

    let effects = driver.step(Event::Unload(Unload {
        model: a.model,
        replica: Some(a.primary()),
        idle_for: Some(Duration::ZERO),
        started_at: None,
    }));
    for (op, _, _) in starts(&effects) {
        driver.complete_op(op, Ok(OpResult::Done));
    }
    assert!(driver.core().residents.contains(&a.model));

    let rows: Vec<_> = slot_rows(&mut driver)
        .into_iter()
        .filter(|row| row.resident == a.model)
        .collect();
    // The pool is still a resident, and the replicas that are up list with their own
    // cards and the pool's gpu mode (R5.4); the idle-unloaded primary does not.
    assert_eq!(rows.len(), 2, "the two replicas that are still up list");
    assert!(rows.iter().all(|row| row.replica != a.primary()));
    assert!(rows
        .iter()
        .all(|row| row.cards == Some(BTreeSet::from([1])) || row.cards == Some(BTreeSet::from([2]))));
    assert!(rows
        .iter()
        .all(|row| row.gpu_mode == Some(flowtilla_config::placements::GpuMode::Pool)));
    driver.assert_invariants();
}

/// The `/slots` rows of the residents (R5.3, R5.4).
fn slot_rows(driver: &mut Driver) -> Vec<flowtilla_router::core::types::SlotTarget> {
    let effects = driver.step(Event::Views(Views::Slots));
    effects
        .iter()
        .find_map(|effect| match effect {
            Effect::Reply(Reply::Slots(rows)) => Some(rows.clone()),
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
        .unwrap_or_default()
}

// ------------------------------------------------- two olds, one swap (S1) ----

/// A model with one engine per card SET named here (the review probe's `model_on`):
/// the engine's own cards are the set, which is what S6's conflict read and S5's
/// olds list use for a model with no placements of its own.
fn model_on(driver: &mut Driver, name: &str, card_sets: &[&[Card]]) -> (ModelId, Vec<ReplicaId>) {
    let model = driver.core_mut().next_model();
    let replicas: Vec<ReplicaId> = card_sets
        .iter()
        .map(|cards| {
            cold_replica(
                driver.core_mut(),
                model,
                Some(cards.iter().copied().collect::<BTreeSet<Card>>()),
            )
        })
        .collect();
    registered_model(driver.core_mut(), name, model, replicas.clone(), Vec::new());
    if replicas.len() > 1 {
        driver.core_mut().models.get_mut(&model).expect("the model").pool = true;
    }
    (model, replicas)
}

/// Answer the ops the core has started, one at a time, until `turn` is granted or
/// the script runs out (the review probe's `drive`): a park is answered parked
/// (S7), a load loaded and every other ending done. The `(kind, replica)` of each
/// op answered, in order.
fn drive_until_granted(driver: &mut Driver, turn: TurnId, limit: usize) -> Vec<(OpKind, ReplicaId)> {
    let mut log = Vec::new();
    for _ in 0..limit {
        if granted(driver, turn) {
            break;
        }
        let Some((op, kind, replica)) = pending_op(driver, 0) else {
            break;
        };
        log.push((kind, replica));
        let result = match kind {
            OpKind::Load => Ok(OpResult::Loaded { measured_mib: None }),
            OpKind::Park => Ok(OpResult::Parked { held_mib: 1000 }),
            OpKind::Unload | OpKind::Evict | OpKind::Sleep | OpKind::WakeFromSleep => Ok(OpResult::Done),
        };
        driver.complete_op(op, result);
        driver.assert_invariants();
    }
    log
}

/// The review's HIGH (logs/probe_review_ds.rs `probe_two_olds_cache_on`): with the
/// model cache on and TWO olds, the swap parks them one at a time (S1 step 5,
/// `serve/router.py` L1478-1488) and starts the new model's load only when every
/// one of them is out (L1489-1491). An old that has left `residents` is out of the
/// swap's olds: left in the record, `out_old` names the first one on every pass, so
/// the second never leaves `residents`, `next_old` keeps picking it (a `Parked`
/// replica counts as up for `next_loaded`) and `pool::next_up` has no replica left
/// to end - no op opens, nothing is in flight and the swap wedges `Unloading` while
/// the new model waits for its queue deadline.
#[test]
fn two_olds_are_parked_in_turn_before_the_new_model_loads() {
    let mut driver = Driver::new(Config {
        cache_mib: 40 * 1024,
        co_resident: true,
        ..Config::default()
    });
    let (a, a_replicas) = model_on(&mut driver, "A", &[&[0]]);
    let (b, b_replicas) = model_on(&mut driver, "B", &[&[1]]);
    let (c, c_replicas) = model_on(&mut driver, "C", &[&[0, 1]]);
    let first = chat(&mut driver, a, None, "chat\nA");
    driver.step(Event::Leave(first));
    let second = chat(&mut driver, b, None, "chat\nB");
    driver.step(Event::Leave(second));
    assert_eq!(driver.core().residents, vec![a, b], "both olds stand (T4)");

    let turn = join_generation(&mut driver, c, None, "chat\nC");
    let log = drive_until_granted(&mut driver, turn, 24);

    assert_eq!(
        log,
        vec![
            (OpKind::Park, a_replicas[0]),
            (OpKind::Park, b_replicas[0]),
            (OpKind::Load, c_replicas[0]),
        ],
        "S1 step 5 parks both olds before S1 step 7 loads the new model"
    );
    assert!(granted(&driver, turn), "C serves the request that made it load");
    assert_eq!(driver.core().residents, vec![c], "both olds left `residents`");
    assert!(driver.core().swap.is_none(), "the swap is finished");
    driver.assert_invariants();
}

/// The review's HIGH with a pool old (logs/probe_review_ds.rs
/// `probe_two_olds_cache_on_with_pool_old`): P1 makes an old every one of its
/// replicas, so a pool's old is parked replica by replica and leaves `residents`
/// only when the last of them is out. The stale first old must not shadow it.
#[test]
fn a_pool_old_is_parked_on_every_replica_before_the_next_old_leaves() {
    let mut driver = Driver::new(Config {
        cache_mib: 40 * 1024,
        co_resident: true,
        ..Config::default()
    });
    let (a, a_replicas) = model_on(&mut driver, "A", &[&[0]]);
    let (b, b_replicas) = model_on(&mut driver, "B", &[&[1], &[2]]);
    let (c, c_replicas) = model_on(&mut driver, "C", &[&[0, 1, 2]]);
    let first = chat(&mut driver, a, None, "chat\nA");
    driver.step(Event::Leave(first));
    let second = chat(&mut driver, b, None, "chat\nB");
    driver.step(Event::Leave(second));
    assert_eq!(driver.core().residents, vec![a, b], "both olds stand (T4)");

    let turn = join_generation(&mut driver, c, None, "chat\nC");
    let log = drive_until_granted(&mut driver, turn, 24);

    assert_eq!(
        log,
        vec![
            (OpKind::Park, a_replicas[0]),
            (OpKind::Park, b_replicas[0]),
            (OpKind::Park, b_replicas[1]),
            (OpKind::Load, c_replicas[0]),
        ],
        "P1: a pool's old is parked on every replica before the swap moves on"
    );
    assert!(granted(&driver, turn), "C serves the request that made it load");
    assert_eq!(driver.core().residents, vec![c], "both olds left `residents`");
    driver.assert_invariants();
}

/// The cache off, the same two olds: S7 is the cache's, so the olds are ENDED
/// (`replica.swap_out()`, `serve/router.py` L1483) and `ended_old` takes each out
/// of `residents` itself - which is why the stale first old never shadowed the
/// second here. This pins that path against the fix.
#[test]
fn two_olds_are_ended_in_turn_with_the_cache_off() {
    let mut driver = Driver::new(Config {
        co_resident: true,
        ..Config::default()
    });
    let (a, a_replicas) = model_on(&mut driver, "A", &[&[0]]);
    let (b, b_replicas) = model_on(&mut driver, "B", &[&[1]]);
    let (c, c_replicas) = model_on(&mut driver, "C", &[&[0, 1]]);
    let first = chat(&mut driver, a, None, "chat\nA");
    driver.step(Event::Leave(first));
    let second = chat(&mut driver, b, None, "chat\nB");
    driver.step(Event::Leave(second));
    assert_eq!(driver.core().residents, vec![a, b], "both olds stand (T4)");

    let turn = join_generation(&mut driver, c, None, "chat\nC");
    let log = drive_until_granted(&mut driver, turn, 24);

    assert_eq!(
        log,
        vec![
            (OpKind::Unload, a_replicas[0]),
            (OpKind::Unload, b_replicas[0]),
            (OpKind::Load, c_replicas[0]),
        ],
        "S1 step 5 ends both olds before S1 step 7 loads the new model"
    );
    assert!(granted(&driver, turn), "C serves the request that made it load");
    assert_eq!(driver.core().residents, vec![c], "both olds left `residents`");
    driver.assert_invariants();
}
