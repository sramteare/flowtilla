//! TM8 store: a `RequestEnded` that carries a summary stores it in the
//! turn's model's history exactly once - even where the lease is stale, the
//! turn has tombstoned or the record was already pushed (lane F, TM8,
//! `DeepSeek` F1 on the hook).
//!
//! Python: the history row is written in the request's `finally` whenever
//! `st["busy"]` is set (`basalt @ 0db0a4faa serve/service.py` 2283-2337),
//! and `busy` is set when the prompt goes to the engine (1852, 2459): EVERY
//! request that reached the engine gets a row, whatever ended it - stop,
//! length, cancel, disconnect, error, an engine that died or was replaced
//! mid-request. The lease check still decides everything else: a stale lease
//! does not end the turn, release the replica or change any state but the
//! history.
//!
//! The tests drive a granted turn through `Driver`, the way
//! `tests/records_tm8_hook.rs` does.

use std::collections::BTreeSet;

use flowtilla_router::api::RequestSummary;
use flowtilla_router::core::state::{Config, Model, Placement, Replica, Tombstone};
use flowtilla_router::core::types::{
    Effect, Event, Generation, ModelId, Need, ReplicaId, ReplicaState, Reply, Turn, TurnId, TurnKind, TurnState, Views,
};
use flowtilla_router::driver::Driver;
use flowtilla_router::records::{rows, REQUESTS_SHOWN};

/// The summary the route reports, every field set to a value no default has,
/// so a stored summary equal to this one is exactly the reported one (the
/// keys are the history row's, `basalt @ 0db0a4faa serve/service.py
/// 2325-2337`).
fn reported(tag: u32) -> RequestSummary {
    RequestSummary {
        path: format!("/v1/chat/completions#{tag}"),
        slot: Some(tag),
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

/// A model resident on one card, with one replica at a fresh generation, and
/// that generation (the pattern of `tests/records_tm8_hook.rs`'s `resident`).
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
/// `tests/records_tm8_hook.rs`'s `running`).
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

/// Two request turns granted to the one resident replica, counted as the
/// m5 test of `tests/core_driver.rs` counts them.
fn two_granted(driver: &mut Driver) -> (ModelId, ReplicaId, Generation, TurnId, TurnId) {
    let (model, replica, generation) = resident(driver);
    let turn_a = running(driver.core_mut(), model, replica, generation);
    let turn_b = running(driver.core_mut(), model, replica, generation);
    driver.core_mut().running = 2;
    driver.core_mut().running_by.insert(model, 2);
    driver.core_mut().in_flight.insert(replica, 2);
    (model, replica, generation, turn_a, turn_b)
}

/// The model's history rows, newest last.
fn history(driver: &Driver, model: ModelId) -> Vec<flowtilla_router::api::RequestRecord> {
    driver
        .core()
        .history
        .get(&model)
        .map_or_else(Vec::new, |records| records.iter().cloned().collect())
}

/// The integrator's order: a turn is granted once and the route ends it once
/// with the grant's generation, so a `RequestEnded` on a stale lease is a
/// duplicate or buggy report, not an engine replaced mid-request. A stale
/// report for a turn that still runs stores NOTHING - the turn's own end, the
/// `RequestEnded` on its grant's generation, stores the one row (`basalt @
/// 0db0a4faa serve/service.py` 2325-2337 writes a row per finished request).
/// The stale lease moves no state but the history, and is still logged.
///
/// The property: a stale-generation `RequestEnded` with a summary stores no
/// record while the turn runs; the real end that follows stores exactly one
/// record carrying the REAL report's summary; the turn's and the replica's
/// state do not move on the stale report; the stale lease is logged.
#[test]
fn a_stale_generation_request_ended_stores_nothing_until_the_real_end_stores_the_one_record() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let turn = running(driver.core_mut(), model, replica, generation);
    driver.core_mut().running = 1;
    driver.core_mut().running_by.insert(model, 1);
    driver.core_mut().in_flight.insert(replica, 1);
    let before_turns = driver.core().turns.clone();
    let before_replicas = driver.core().replicas.clone();
    // A generation the turn does not run on: the lease is stale.
    let stale = Generation(generation.0 + 1);
    let effects = driver.step(Event::RequestEnded {
        turn,
        replica,
        generation: stale,
        summary: Some(Box::new(reported(1))),
    });
    let records = history(&driver, model);
    assert!(
        records.is_empty(),
        "the stale report stores nothing while the turn runs: {records:?}"
    );
    assert_eq!(
        driver.core().turns,
        before_turns,
        "the stale lease does not end the turn"
    );
    assert_eq!(
        driver.core().replicas,
        before_replicas,
        "the stale lease releases nothing"
    );
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Log { line } if line.contains("stale lease")
        )),
        "the stale lease is still logged: {effects:?}"
    );
    // The turn's own end follows, on its grant's generation.
    let real = reported(2);
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(real.clone())),
    });
    let records = history(&driver, model);
    assert_eq!(records.len(), 1, "the real end stores exactly one record: {records:?}");
    assert_eq!(records[0].turn, turn, "the record names the turn");
    assert_eq!(records[0].replica, replica, "the record names the replica");
    // TG1b-2: the router writes the record's slot from the turn's live entry; no
    // TurnStarted came here, so the stored slot is None.
    let real = RequestSummary { slot: None, ..real };
    assert_eq!(
        records[0].summary.as_ref(),
        Some(&real),
        "the record carries the real end's summary, not the stale report's"
    );
}

/// A `Failed` turn never reached an engine: only queued turns become `Failed`,
/// so Python's `busy` was never set and its `finally` writes no row (`basalt @
/// 0db0a4faa serve/service.py` 2283-2285, 2325). A `RequestEnded` that reports
/// a summary for it stores nothing, tombstone or no tombstone.
///
/// The property: a `Failed` (tombstoned) turn with a summary stores no record;
/// the turn's state does not move.
#[test]
fn a_failed_turn_with_a_summary_stores_no_record() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let turn = running(driver.core_mut(), model, replica, generation);
    // The turn failed: `Failed` in the books, its tombstone standing - the
    // shape `/v1/chat`'s PreGrantGuard leaves after a refusal.
    match driver.core_mut().turns.get_mut(&turn) {
        Some(entry) => entry.state = TurnState::Failed,
        None => panic!("the turn is in the books"),
    }
    let now = driver.now();
    driver.core_mut().tombstones.insert(
        turn,
        Tombstone {
            model,
            kind: TurnKind::Request,
            at: now,
        },
    );
    let before_turns = driver.core().turns.clone();
    let effects = driver.step(Event::RequestEnded {
        turn,
        replica,
        generation: Generation(generation.0 + 1),
        summary: Some(Box::new(reported(2))),
    });
    let records = history(&driver, model);
    assert!(
        records.is_empty(),
        "a Failed turn never reached an engine, so it stores no row: {records:?}"
    );
    assert_eq!(driver.core().turns, before_turns, "the store moves no turn");
    assert!(
        !effects.iter().any(|effect| matches!(effect, Effect::Reply(_))),
        "the store answers nothing: {effects:?}"
    );
}

/// A `Load`/preload turn is no request: its `RequestEnded` with a summary
/// stores no row, as `on_leave` stores none for it (F8/F9: a preload or a
/// `/v1/load` is no request). The kind check in `store_ended_summary` mirrors
/// `on_leave`'s `kind == TurnKind::Request`.
///
/// The property: a preload turn's `RequestEnded` with a summary stores no
/// record.
#[test]
fn a_preload_turns_request_ended_stores_no_record() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    // A preload turn that never ran: `Left` in the books, so its end is a
    // stale report to `store_ended_summary`, which checks the kind first.
    let turn = driver.core_mut().next_turn();
    driver.core_mut().turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Preload,
            // F8: "once granted it holds nothing".
            holds: false,
            own_generation: false,
            state: TurnState::Left,
            error: None,
            session: None,
            prefix: String::new(),
            live: None,
        },
    );
    let effects = driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(reported(30))),
    });
    let records = history(&driver, model);
    assert!(
        records.is_empty(),
        "a preload turn is no request, so it stores no row: {records:?}"
    );
    assert!(
        !effects.iter().any(|effect| matches!(effect, Effect::Reply(_))),
        "the store answers nothing: {effects:?}"
    );
}

/// The hook's own order: the turn's `Leave` pushes its record with no summary
/// (the `Leave` event carries none), and the `RequestEnded` that follows - the
/// engine's release, with the route's summary - attaches to that record
/// instead of pushing a second one. History order is the order requests ended,
/// as Python's appends are (`basalt @ 0db0a4faa serve/service.py` 2325).
///
/// The property: a `Leave` then a `RequestEnded` for one turn leave one
/// record, and it carries the summary.
#[test]
fn a_leave_then_request_ended_stores_one_record_carrying_the_summary() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let turn = running(driver.core_mut(), model, replica, generation);
    driver.core_mut().running = 1;
    driver.core_mut().running_by.insert(model, 1);
    driver.core_mut().in_flight.insert(replica, 1);
    // The turn leaves first: its record stands with no summary.
    driver.step(Event::Leave(turn));
    let records = history(&driver, model);
    assert_eq!(records.len(), 1, "the leave pushed the record: {records:?}");
    assert!(records[0].summary.is_none(), "the leave carries no summary");
    // The engine's release follows, with the route's summary.
    let summary = reported(3);
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation: Generation(generation.0 + 1),
        summary: Some(Box::new(summary.clone())),
    });
    let records = history(&driver, model);
    assert_eq!(records.len(), 1, "one record, the summary attached: {records:?}");
    assert_eq!(records[0].turn, turn);
    assert_eq!(
        records[0].summary.as_ref(),
        Some(&summary),
        "the record carries the summary"
    );
}

/// The end-once invariant: a turn ends once, so a second `RequestEnded` for
/// the same turn (the guard's `Drop` after a path that already ended it, or a
/// duplicate report) must not push a second row, and must not overwrite the
/// first row's summary either: the store attaches only where the record carries
/// none, and drops a duplicate.
///
/// The property: a `RequestEnded` twice leaves one record carrying the FIRST
/// report's summary.
#[test]
fn a_request_ended_twice_stores_one_record() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let turn = running(driver.core_mut(), model, replica, generation);
    driver.core_mut().running = 1;
    driver.core_mut().running_by.insert(model, 1);
    driver.core_mut().in_flight.insert(replica, 1);
    let first = reported(4);
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(first.clone())),
    });
    // The turn has left: the second report's lease is stale whatever it names.
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation: Generation(generation.0 + 1),
        summary: Some(Box::new(reported(5))),
    });
    let records = history(&driver, model);
    assert_eq!(records.len(), 1, "one record for one request: {records:?}");
    // TG1b-2: the router writes the record's slot from the turn's live entry; no
    // TurnStarted came here, so the stored slot is None.
    let first = RequestSummary { slot: None, ..first };
    assert_eq!(
        records[0].summary.as_ref(),
        Some(&first),
        "the FIRST summary is kept: the duplicate report does not overwrite it"
    );
}

/// The summary must never be dropped, but it cannot be placed where no model
/// is known: a turn the core has never seen - no books, no tombstone - names
/// no model, and the report is logged and dropped.
///
/// The property: an unknown turn's summary is logged, naming the turn, and no
/// record is stored anywhere.
#[test]
fn an_unknown_turn_with_a_summary_is_logged_and_stores_no_record() {
    let mut driver = Driver::new(Config::default());
    let unknown = TurnId(9999);
    let effects = driver.step(Event::RequestEnded {
        turn: unknown,
        replica: ReplicaId(0),
        generation: Generation(0),
        summary: Some(Box::new(reported(6))),
    });
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Log { line } if line.contains("names no model")
        )),
        "the dropped summary is logged, naming the turn: {effects:?}"
    );
    assert!(
        effects.iter().any(|effect| matches!(
            effect,
            Effect::Log { line } if line.contains("9999")
        )),
        "the log line names the turn: {effects:?}"
    );
    assert!(
        driver.core().history.is_empty(),
        "no record is stored for a turn no model is known for: {:?}",
        driver.core().history
    );
}

/// The settle order: Python numbers and appends the history row in ONE step
/// when the request settles - `account.requests_done += 1`
/// (`basalt @ 0db0a4faa serve/service.py` 2304), then
/// `self.history.append({"id": f"r_{account.requests_done:04d}", ...})` (2325),
/// so the history is in settle order, which is number order. Two requests end
/// (`Leave`) in order A, B; their summaries arrive B then A: B settles first
/// and is numbered 1, A settles second and is numbered 2, and A's record moves
/// to the back when its summary is stored.
///
/// The golden: `tests/data/accounting_tm10b2a/golden.json` key `settle_order`
/// records the real server over two concurrent requests: the history in
/// settle order, bravo `r_0001` then alpha `r_0002`.
///
/// The property: the history is [B, A], each record carrying its own summary,
/// numbered in the order the summaries settled: B is `r_0001`, A is `r_0002`.
#[test]
fn summaries_number_and_order_the_history_as_they_settle() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation, turn_a, turn_b) = two_granted(&mut driver);
    // A and B end, in that order: the records stand [A, B].
    driver.step(Event::Leave(turn_a));
    driver.step(Event::Leave(turn_b));
    let records = history(&driver, model);
    assert_eq!(
        records.iter().map(|record| record.turn).collect::<Vec<_>>(),
        vec![turn_a, turn_b],
        "the records stand in the order the requests ended"
    );
    // The summaries arrive B then A: each attaches to its own record.
    let summary_b = reported(7);
    let summary_a = reported(8);
    driver.step(Event::RequestEnded {
        turn: turn_b,
        replica,
        generation: Generation(generation.0 + 1),
        summary: Some(Box::new(summary_b.clone())),
    });
    driver.step(Event::RequestEnded {
        turn: turn_a,
        replica,
        generation: Generation(generation.0 + 1),
        summary: Some(Box::new(summary_a.clone())),
    });
    let records = history(&driver, model);
    let turns: Vec<TurnId> = records.iter().map(|record| record.turn).collect();
    assert_eq!(
        turns,
        vec![turn_b, turn_a],
        "summaries number and order the history as they settle (service.py 2304/2325)"
    );
    assert_eq!(
        records[0].summary.as_ref(),
        Some(&summary_b),
        "B's record carries B's summary: B settled first and never moved"
    );
    assert_eq!(
        records[1].summary.as_ref(),
        Some(&summary_a),
        "A's record carries A's summary: A settled second and moved to the back"
    );
    // The rendered view is the requests page's, newest first (`hist[::-1]`,
    // `basalt @ 0db0a4faa serve/service.py` 1246), rendered through the same
    // `rows` the TM8 rows tests call: A settled last and stands newest, so
    // the rows carry A's id first - B is `r_0001`, the request that settled
    // first, A is `r_0002`.
    let built = rows(&records, REQUESTS_SHOWN);
    assert_eq!(built.len(), 2, "both settled requests render a row: {built:?}");
    assert_eq!(
        built[0]["id"].as_str(),
        Some("r_0002"),
        "A, settled second, renders r_0002: {built:?}"
    );
    assert_eq!(
        built[1]["id"].as_str(),
        Some("r_0001"),
        "B, settled first, renders r_0001: {built:?}"
    );
}

/// F3's `requests` row: the history view answers the model's records newest
/// last (`Service.history`, `basalt @ 0db0a4faa serve/service.py` 226, 2325).
///
/// The property: two turns of one model end with summaries; `Views::History`
/// returns them newest last, each carrying its own summary.
#[test]
fn views_history_returns_two_turns_summaries_newest_last() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation, turn_a, turn_b) = two_granted(&mut driver);
    driver.step(Event::RequestEnded {
        turn: turn_a,
        replica,
        generation,
        summary: Some(Box::new(reported(9))),
    });
    driver.step(Event::RequestEnded {
        turn: turn_b,
        replica,
        generation,
        summary: Some(Box::new(reported(10))),
    });
    let effects = driver.step(Event::Views(Views::History(model)));
    let mut seen = None;
    for effect in &effects {
        if let Effect::Reply(Reply::History(records)) = effect {
            seen = Some(records.clone());
        }
    }
    let Some(records) = seen else {
        panic!("the view answers");
    };
    let turns: Vec<TurnId> = records.iter().map(|record| record.turn).collect();
    assert_eq!(turns, vec![turn_a, turn_b], "newest last: {turns:?}");
    assert!(
        records.iter().all(|record| record.summary.is_some()),
        "each record carries its summary: {records:?}"
    );
    assert_eq!(
        records[0].summary.as_ref().map(|summary| summary.path.clone()),
        Some("/v1/chat/completions#9".to_string()),
        "the first record is the first request's"
    );
    assert_eq!(
        records[1].summary.as_ref().map(|summary| summary.path.clone()),
        Some("/v1/chat/completions#10".to_string()),
        "the second record is the second request's"
    );
}

/// The ring: the history is bounded by `HISTORY_LIMIT` (500) as the normal
/// push is (`bounds.rs` 145; Python's `collections.deque(maxlen=500)`,
/// `basalt @ 0db0a4faa serve/service.py` 251).
///
/// The property: 520 requests ending on one model leave the newest 500, the
/// first twenty out.
#[test]
fn the_ring_keeps_500_of_520() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let mut turns = Vec::new();
    for tag in 0..520_u32 {
        let turn = running(driver.core_mut(), model, replica, generation);
        turns.push(turn);
        driver.step(Event::RequestEnded {
            turn,
            replica,
            generation,
            summary: Some(Box::new(reported(tag))),
        });
    }
    let records = history(&driver, model);
    assert_eq!(
        records.len(),
        500,
        "the ring holds HISTORY_LIMIT records: {}",
        records.len()
    );
    let kept: Vec<TurnId> = records.iter().map(|record| record.turn).collect();
    assert_eq!(kept, turns[20..], "the twenty oldest are out, newest last");
    assert_eq!(
        records[499].summary.as_ref().map(|summary| summary.path.clone()),
        Some("/v1/chat/completions#519".to_string()),
        "the newest is the 520th request's"
    );
}
