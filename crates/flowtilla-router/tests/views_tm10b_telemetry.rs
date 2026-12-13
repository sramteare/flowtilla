//! TM10b-1 G2: the router's own `/metrics` figures, `views::telemetry_of`
//! (`crates/flowtilla-router/src/views.rs`), read through
//! `Event::Views(Views::Telemetry)` and its `Effect::Reply(Reply::Telemetry(..))`.
//!
//! Python: `basalt @ 0db0a4faa serve/router.py` 784-817 (`swap_status` with
//! `waiting: len(self.queue)`, the pool's replicas, the `t.holds` queue filter
//! the reader applies) and `serve/service.py` 444-448, 473 (`load_progress`'s
//! `kind`: "weights" or "wake").
//!
//! The Core is built the way `tests/views.rs` and `tests/records_tm8_store.rs`
//! build it - `Driver::new` over the books, states set through `core_mut()` -
//! and the read's `now` is driven explicitly (an hour of headroom on the
//! process clock), never slept on: `waited` and `elapsed` come out exact.

use std::collections::BTreeSet;
use std::time::{Duration, Instant};

use flowtilla_router::core::state::{Config, Core, Model, Replica};
use flowtilla_router::core::types::{
    Cards, Effect, Event, LoadKind, ModelId, Need, Op, OpId, OpKind, QueuedTurn, ReplicaId, ReplicaState, Reply, Swap,
    SwapPhase, SwapView, TelemetryView, Turn, TurnId, TurnKind, TurnState, Views,
};
use flowtilla_router::driver::Driver;

/// A driver over empty books, the way `tests/views.rs` starts one.
fn driver() -> Driver {
    Driver::new(Config::default())
}

/// The read's `now`: an hour ahead of the process start, so every `at` and
/// `since` under it is a real past instant and `waited`/`elapsed` are exact
/// without a sleep.
fn clock() -> Instant {
    Instant::now() + Duration::from_secs(3600)
}

/// `secs` before `now`.
fn ago(now: Instant, secs: u64) -> Instant {
    match now.checked_sub(Duration::from_secs(secs)) {
        Some(at) => at,
        None => panic!("the clock's hour of headroom covers {secs}s"),
    }
}

/// Stands `name` up on the books over `replicas`, a pool or not.
fn register(driver: &mut Driver, name: &str, replicas: Vec<ReplicaId>, pool: bool) -> ModelId {
    let model = driver.core().next_model();
    driver.core_mut().models.insert(
        model,
        Model {
            pool,
            ..Model::new(name.to_string(), replicas, Vec::new())
        },
    );
    model
}

/// One engine on the books in `state`, over `cards`.
fn insert_replica(driver: &mut Driver, model: ModelId, state: ReplicaState, cards: Cards) -> ReplicaId {
    let replica = driver.core().next_replica();
    driver.core_mut().replicas.insert(
        replica,
        Replica {
            model,
            state,
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards,
        },
    );
    replica
}

/// The op record a state that carries an op needs (`OpStateMismatch`): one live
/// op per replica, its kind matching the state.
fn insert_op(driver: &mut Driver, op: OpId, target: ReplicaId, kind: OpKind) {
    driver.core_mut().ops.insert(
        op,
        Op {
            target,
            kind,
            deadline: clock() + Duration::from_secs(300),
        },
    );
}

/// A turn waiting in the queue, in queue order, from `at`.
fn queued_turn(driver: &mut Driver, model: ModelId, holds: bool, at: Instant, now: Instant) -> TurnId {
    let turn = driver.core().next_turn();
    driver.core_mut().turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds,
            own_generation: false,
            state: TurnState::Queued {
                at,
                deadline: now + Duration::from_secs(300),
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    driver.core_mut().queue.push_back(turn);
    turn
}

/// The one telemetry reply of a read's effects.
fn telemetry(effects: &[Effect]) -> TelemetryView {
    match effects {
        [Effect::Reply(Reply::Telemetry(view))] => (**view).clone(),
        other => panic!("the telemetry read answers one Telemetry reply, got {other:?}"),
    }
}

/// The read through the event, at the read's own `now`.
fn read(driver: &mut Driver, now: Instant) -> TelemetryView {
    telemetry(&driver.core_mut().handle(Event::Views(Views::Telemetry), now))
}

/// The read at the reader's own door - what `Event::Views` dispatches to - for
/// the queue states the core's invariants reject (`QueueEntry`, `StrayTurn`),
/// which a read through the event could never reach.
fn read_direct(core: &mut Core, now: Instant) -> TelemetryView {
    telemetry(&flowtilla_router::views::on_views(core, Views::Telemetry, now))
}

/// One `ModelView` per registered model, in the books' order (the `BTreeMap`
/// over `ModelId`, ids never reused - not the name order), the pool's flag
/// standing, its replicas in `Model::replicas` order with the primary first,
/// and a replica id the books do not carry skipped, never unwrapped.
#[test]
fn models_come_in_map_order_with_pool_flags_and_replica_order() {
    let now = clock();
    let mut driver = driver();
    // The pool registers first, so the books' order is NOT the name order: a
    // builder that sorted by name (or reversed) fails here.
    let zeta = driver.core().next_model();
    let r2 = insert_replica(&mut driver, zeta, ReplicaState::Cold, Some(BTreeSet::from([0u32])));
    let r3 = insert_replica(&mut driver, zeta, ReplicaState::Cold, Some(BTreeSet::from([1u32])));
    let ghost = driver.core().next_replica(); // an id the books never filled in
    driver.core_mut().models.insert(
        zeta,
        Model {
            pool: true,
            ..Model::new("zeta".to_string(), vec![r2, r3, ghost], Vec::new())
        },
    );
    let alpha = driver.core().next_model();
    let r1 = insert_replica(&mut driver, alpha, ReplicaState::Cold, None);
    driver
        .core_mut()
        .models
        .insert(alpha, Model::new("alpha".to_string(), vec![r1], Vec::new()));

    let view = read(&mut driver, now);
    assert_eq!(view.models.len(), 2, "one row per registered model");
    assert_eq!(view.models[0].model, "zeta", "the books' order, not the name order");
    assert!(view.models[0].pool, "the pool's flag stands");
    assert_eq!(
        view.models[0].replicas.len(),
        2,
        "the replica id the books do not carry is skipped"
    );
    assert_eq!(view.models[0].replicas[0].replica, r2, "the primary first");
    assert_eq!(view.models[0].replicas[1].replica, r3);
    assert_eq!(
        view.models[0].replicas[0].cards,
        Some(BTreeSet::from([0u32])),
        "the replica's own cards"
    );
    assert_eq!(view.models[1].model, "alpha");
    assert!(!view.models[1].pool, "a non-pool model answers no pool flag");
    assert_eq!(view.models[1].replicas.len(), 1);
    assert_eq!(view.models[1].replicas[0].replica, r1);
}

/// `ReplicaView::generation`: `Some` where the engine stands (every state that
/// carries a generation), `None` while the replica is cold.
#[test]
fn generation_stands_with_the_engine_and_is_none_while_cold() {
    let now = clock();
    let mut driver = driver();
    let model = driver.core().next_model();
    let generation = driver.core().next_generation();
    let cold = insert_replica(&mut driver, model, ReplicaState::Cold, None);
    let resident = insert_replica(
        &mut driver,
        model,
        ReplicaState::Resident {
            placement: None,
            generation,
            pid: None,
            draining: None,
            drain_deadline: None,
        },
        None,
    );
    driver
        .core_mut()
        .models
        .insert(model, Model::new("m".to_string(), vec![cold, resident], Vec::new()));
    // The resident engine's model is counted (OrphanResident).
    driver.core_mut().residents.push(model);

    let view = read(&mut driver, now);
    let replicas = &view.models[0].replicas;
    assert_eq!(replicas[0].generation, None, "Cold carries no generation");
    assert_eq!(
        replicas[1].generation,
        Some(generation),
        "Resident carries its generation"
    );
}

/// `ReplicaView::loading`: the load's kind while a load or a wake runs, `None`
/// with none - `Loading` answers its own `kind` ("weights" or "wake",
/// `basalt @ 0db0a4faa serve/router.py` 1634's reading of `service.py` 473),
/// `Waking` answers a wake (an asleep engine woken, `service.py` 473), and
/// every other state answers none.
#[test]
fn loading_says_the_kind_of_load_under_way() {
    let now = clock();
    let mut driver = driver();
    let model = driver.core().next_model();
    let op_weights = driver.core().next_op();
    let op_wake = driver.core().next_op();
    let op_waking = driver.core().next_op();
    let g1 = driver.core().next_generation();
    let g2 = driver.core().next_generation();
    let g3 = driver.core().next_generation();
    let g4 = driver.core().next_generation();
    let r_weights = insert_replica(
        &mut driver,
        model,
        ReplicaState::Loading {
            op: op_weights,
            placement: None,
            generation: g1,
            pid: None,
            kind: LoadKind::Weights,
        },
        None,
    );
    insert_op(&mut driver, op_weights, r_weights, OpKind::Load);
    let r_wake = insert_replica(
        &mut driver,
        model,
        ReplicaState::Loading {
            op: op_wake,
            placement: None,
            generation: g2,
            pid: None,
            kind: LoadKind::Wake,
        },
        None,
    );
    insert_op(&mut driver, op_wake, r_wake, OpKind::Load);
    let r_waking = insert_replica(
        &mut driver,
        model,
        ReplicaState::Waking {
            op: op_waking,
            placement: None,
            generation: g3,
        },
        None,
    );
    insert_op(&mut driver, op_waking, r_waking, OpKind::WakeFromSleep);
    let r_resident = insert_replica(
        &mut driver,
        model,
        ReplicaState::Resident {
            placement: None,
            generation: g4,
            pid: None,
            draining: None,
            drain_deadline: None,
        },
        None,
    );
    driver.core_mut().models.insert(
        model,
        Model::new(
            "m".to_string(),
            vec![r_weights, r_wake, r_waking, r_resident],
            Vec::new(),
        ),
    );

    let view = read(&mut driver, now);
    let loading: Vec<Option<LoadKind>> = view.models[0].replicas.iter().map(|r| r.loading).collect();
    assert_eq!(
        loading,
        vec![
            Some(LoadKind::Weights),
            Some(LoadKind::Wake),
            Some(LoadKind::Wake),
            None,
        ],
        "each state answers its own load kind, and only those"
    );
}

/// `TelemetryView::queue`: one `QueuedTurn` per queued turn, in queue order,
/// `holds` carried as it stands (the filter is the reader's,
/// `basalt @ 0db0a4faa serve/router.py` 812), `waited` measured from the
/// turn's `at` against the read's `now` (`router.py` 262's `Turn.at`).
#[test]
fn the_queue_answers_every_queued_turn_in_order_with_its_waited() {
    let now = clock();
    let mut driver = driver();
    let model = register(&mut driver, "m", Vec::new(), false);
    // I7: a queue needs a decision under way or a stopping server (M10).
    driver.core_mut().stopping = true;
    queued_turn(&mut driver, model, true, ago(now, 5), now);
    queued_turn(&mut driver, model, false, ago(now, 2), now);

    let view = read(&mut driver, now);
    assert_eq!(
        view.queue,
        vec![
            QueuedTurn {
                model: "m".to_string(),
                holds: true,
                waited: Duration::from_secs(5),
            },
            QueuedTurn {
                model: "m".to_string(),
                holds: false,
                waited: Duration::from_secs(2),
            },
        ],
        "both turns stand, in queue order, holds unfiltered, waited from their `at`"
    );
}

/// The reader's queue skips, at the reader's own door: a granted (non-Queued)
/// turn id still in `core.queue`, an id the books do not carry, and a turn
/// whose model is gone are all states the core's invariants reject (`QueueEntry`
/// and `StrayTurn`, `core/invariants.rs`), so a read through `Event::Views`
/// could never reach them; `views::on_views` - the function the event
/// dispatches to - is where the skips answer.
#[test]
fn granted_dangling_and_modelless_queue_ids_are_skipped() {
    let now = clock();
    let mut driver = driver();
    let model = register(&mut driver, "m", Vec::new(), false);
    driver.core_mut().stopping = true;
    queued_turn(&mut driver, model, true, ago(now, 5), now);
    // A granted turn, still listed in the queue.
    let generation = driver.core().next_generation();
    let resident = insert_replica(
        &mut driver,
        model,
        ReplicaState::Resident {
            placement: None,
            generation,
            pid: None,
            draining: None,
            drain_deadline: None,
        },
        None,
    );
    let granted = driver.core().next_turn();
    driver.core_mut().turns.insert(
        granted,
        Turn {
            model,
            kind: TurnKind::Request,
            holds: true,
            own_generation: false,
            state: TurnState::Running {
                replica: resident,
                generation,
            },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    driver.core_mut().queue.push_back(granted);
    // An id the books never filled in.
    let dangling = driver.core().next_turn();
    driver.core_mut().queue.push_back(dangling);
    // A queued turn whose model is gone.
    queued_turn(&mut driver, ModelId(9999), true, ago(now, 1), now);

    let view = read_direct(driver.core_mut(), now);
    assert_eq!(
        view.queue,
        vec![QueuedTurn {
            model: "m".to_string(),
            holds: true,
            waited: Duration::from_secs(5),
        }],
        "only the live queued turn of a known model answers"
    );
}

/// `TelemetryView::swap`: `waiting` is the queue's length NOW
/// (`basalt @ 0db0a4faa serve/router.py` 791's `len(self.queue)`), never
/// `Swap::waiting` the count from when the swap started; `elapsed` is the
/// read's `now` minus `Swap::since`; a load beside answers `from: None`.
#[test]
fn the_swap_answers_the_queues_length_now_and_its_own_elapsed() {
    let now = clock();
    let mut driver = driver();
    let target = register(&mut driver, "new", Vec::new(), false);
    driver.core_mut().residents.push(target);
    queued_turn(&mut driver, target, true, ago(now, 5), now);
    queued_turn(&mut driver, target, false, ago(now, 2), now);
    driver.core_mut().swap = Some(Swap {
        op: None,
        target,
        from: None,
        olds: Vec::new(),
        phase: SwapPhase::Loading,
        since: ago(now, 3),
        // The count when the swap started: the view must NOT read it.
        waiting: 7,
        waking: Vec::new(),
    });

    let view = read(&mut driver, now);
    assert_eq!(
        view.swap,
        Some(SwapView {
            from: None,
            to: "new".to_string(),
            phase: SwapPhase::Loading,
            elapsed: Duration::from_secs(3),
            waiting: 2,
        }),
        "waiting is the queue's length now (2, not 7), elapsed from `since`"
    );
}

/// The swap names the model it replaces when it replaces one
/// (`basalt @ 0db0a4faa serve/router.py` 790's `s["from"]`).
#[test]
fn the_swap_names_the_model_it_replaces() {
    let now = clock();
    let mut driver = driver();
    let old = register(&mut driver, "old", Vec::new(), false);
    let target = register(&mut driver, "new", Vec::new(), false);
    driver.core_mut().residents.push(target);
    driver.core_mut().swap = Some(Swap {
        op: None,
        target,
        from: Some(old),
        olds: vec![old],
        phase: SwapPhase::Loading,
        since: ago(now, 3),
        waiting: 0,
        waking: Vec::new(),
    });

    let view = read(&mut driver, now);
    assert_eq!(
        view.swap.as_ref().map(|s| s.from.clone()),
        Some(Some("old".to_string()))
    );
    assert_eq!(view.swap.as_ref().map(|s| s.to.clone()), Some("new".to_string()));
}

/// A swap whose target the books do not carry answers `swap: None`: the name
/// of `to` cannot be read, and the Python reads the name off the live service
/// (`basalt @ 0db0a4faa serve/router.py` 790's `s["svc"].model`). The state is
/// invariant-legal - a Loading replica of the unknown model is the swap's
/// `SwapTargetUnknown` loading branch - so it reads through the event.
#[test]
fn a_swap_on_a_model_the_books_do_not_carry_answers_none() {
    let now = clock();
    let mut driver = driver();
    let ghost = driver.core().next_model(); // reserved, never registered
    let op = driver.core().next_op();
    let generation = driver.core().next_generation();
    let replica = insert_replica(
        &mut driver,
        ghost,
        ReplicaState::Loading {
            op,
            placement: None,
            generation,
            pid: None,
            kind: LoadKind::Weights,
        },
        None,
    );
    insert_op(&mut driver, op, replica, OpKind::Load);
    driver.core_mut().swap = Some(Swap {
        op: None,
        target: ghost,
        from: None,
        olds: Vec::new(),
        phase: SwapPhase::Loading,
        since: ago(now, 1),
        waiting: 0,
        waking: Vec::new(),
    });

    let view = read(&mut driver, now);
    assert_eq!(view.swap, None, "the target model is gone: the swap answers none");
}

/// No swap under way answers `swap: None` (`basalt @ 0db0a4faa
/// serve/router.py` 786-787: no `self.swap`, no status).
#[test]
fn no_swap_answers_none() {
    let now = clock();
    let mut driver = driver();
    let view = read(&mut driver, now);
    assert_eq!(view.swap, None);
}
