//! TM8 hook: `Event::RequestEnded` carries a `RequestSummary` the route
//! reports, and the router stores it on the finished request's record without
//! ever reading it (lane F, TM8). The two tests drive a granted turn to its
//! end through the driver, the way `tests/core_driver.rs` does, once with a
//! `Some(summary)` and once with `None`.

use std::collections::BTreeSet;

use flowtilla_router::api::RequestSummary;
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Event, Generation, ModelId, Need, ReplicaId, ReplicaState, Turn, TurnId, TurnKind, TurnState,
};
use flowtilla_router::driver::Driver;

/// The summary the route reports, every field set to a value no default has,
/// so a stored summary equal to this one is exactly the reported one (the
/// keys are the history row's, `basalt @ 0db0a4faa serve/service.py 2325-2337`).
fn reported() -> RequestSummary {
    RequestSummary {
        path: "/v1/chat/completions".to_string(),
        slot: Some(2),
        started_unix_s: 1_700_000_000.5,
        duration_s: 1.25,
        finish: "stop".to_string(),
        prompt_tokens: 11,
        reused: Some(3),
        output_tokens: 7,
        prompt_ms: Some(40.0),
        decode_ms: Some(80.0),
        generated: Some(9),
        ttft_s: Some(0.1),
        drafts_offered: Some(4),
        drafts_accepted: Some(2),
        hit_rate: Some(0.5),
        pcie_share: Some(0.25),
        ssd_share: Some(0.75),
        draft_len: Some(3.5),
    }
}

/// A model resident on no cards, with one replica at a fresh generation, and
/// that generation (the pattern of `tests/core_driver.rs`'s `resident`).
fn resident(driver: &mut Driver) -> (ModelId, ReplicaId, Generation) {
    let core = driver.core_mut();
    let model = core.next_model();
    let replica = core.next_replica();
    let generation = core.next_generation();
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([0u32])),
            gpu_mode: None,
        },
    );
    core.replicas.insert(
        replica,
        Replica {
            model,
            state: ReplicaState::Resident {
                placement: Some(placement),
                generation,
                pid: Some(4242),
                draining: None,
                drain_deadline: None,
            },
            ram_need: Need::Unmeasured,
            size_bytes: None,
            cards: None,
        },
    );
    core.models.insert(
        model,
        Model {
            active: Some(placement),
            ..Model::new("m".to_string(), vec![replica], vec![placement])
        },
    );
    core.residents.push(model);
    core.current = Some(model);
    (model, replica, generation)
}

/// A turn granted to `replica` on `generation` (the pattern of
/// `tests/core_driver.rs`'s `running`).
fn running(
    core: &mut flowtilla_router::core::state::Core,
    model: ModelId,
    replica: ReplicaId,
    generation: Generation,
) -> TurnId {
    let turn = core.next_turn();
    core.turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds: true,
            own_generation: true,
            state: TurnState::Running { replica, generation },
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    turn
}

/// A turn granted to the resident replica, counted as the m5 test of
/// `tests/core_driver.rs` counts it.
fn granted(driver: &mut Driver) -> (ModelId, ReplicaId, TurnId) {
    let (model, replica, generation) = resident(driver);
    let turn = running(driver.core_mut(), model, replica, generation);
    driver.core_mut().running = 1;
    driver.core_mut().running_by.insert(model, 1);
    driver.core_mut().in_flight.insert(replica, 1);
    (model, replica, turn)
}

/// Python: adapted: the history row is the Python's `self.history.append`
/// (`basalt @ 0db0a4faa serve/service.py 2325-2337`); here the row's engine
/// figures arrive with the end, not with the engine's `last`.
///
/// The property: a `RequestEnded` that reports a summary leaves its model's
/// history a record carrying exactly that summary.
#[test]
fn a_request_ended_with_a_summary_stores_that_summary_in_the_history_record() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, turn) = granted(&mut driver);
    let TurnState::Running { generation, .. } = driver.core().turns[&turn].state else {
        panic!("the turn is running")
    };
    let summary = reported();
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(summary.clone())),
    });
    let Some(records) = driver.core().history.get(&model) else {
        panic!("the ended request leaves its record with its model");
    };
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(records[0].turn, turn);
    assert_eq!(records[0].replica, replica);
    // TG1b-2: the router writes the record's slot from the turn's live entry; no
    // TurnStarted came here, so the stored slot is None.
    let summary = RequestSummary { slot: None, ..summary };
    assert_eq!(records[0].summary.as_ref(), Some(&summary), "{:?}", records[0].summary);
}

/// Python: adapted: as the test above - the Python row always has its figures,
/// the Rust hook carries `None` until the route fills it.
///
/// The property: a `RequestEnded` that reports nothing leaves the record's
/// summary `None`.
#[test]
fn a_request_ended_without_a_summary_leaves_the_history_record_summary_none() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, turn) = granted(&mut driver);
    let TurnState::Running { generation, .. } = driver.core().turns[&turn].state else {
        panic!("the turn is running")
    };
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: None,
    });
    let Some(records) = driver.core().history.get(&model) else {
        panic!("the ended request leaves its record with its model");
    };
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(records[0].turn, turn);
    assert_eq!(records[0].replica, replica);
    assert!(records[0].summary.is_none(), "{:?}", records[0].summary);
}
