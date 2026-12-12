//! TG1b-2 run (i-a): the router's live slot table - a granted request's start
//! (`Event::TurnStarted`), the sticky slot the core gives it, the slot its record
//! carries when it ends, and the `/slots` read's `live` rows.
//!
//! Python: `_slot_of` (`basalt @ 0db0a4faa serve/service.py` 1659-1667) is the
//! whole rule - the LOWEST index below the engine's batch that no other running
//! request holds, kept to the request's end and re-asked on every look (1677,
//! 1700, and the history row's `slot` at 2326). A request that never started has
//! no `st` to ask, so its row carries no slot.
//!
//! The tests drive a granted turn through `Driver`, the way
//! `tests/records_tm8_store.rs` does, and read the `/slots` rows through
//! `Views::Slots`, the way `tests/views.rs`'s `slots` helper does.

use std::collections::BTreeSet;
use std::sync::Arc;

use flowtilla_router::api::RequestSummary;
use flowtilla_router::core::invariants::Violation;
use flowtilla_router::core::state::{Config, Core, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Effect, Event, Generation, LiveTurn, ModelId, Need, ReplicaId, ReplicaState, Reply, SlotTarget, Turn, TurnId,
    TurnKind, TurnLive, TurnStart, TurnState, Views,
};
use flowtilla_router::driver::Driver;

/// The summary the route reports, every field set to a value no default has, so
/// a stored summary equal to this one is exactly the reported one; `slot` is the
/// ROUTE's own figure, which `on_leave` overwrites with the live entry's (the
/// keys are the history row's, `basalt @ 0db0a4faa serve/service.py
/// 2325-2337`).
fn reported(tag: u32, slot: Option<u32>) -> RequestSummary {
    RequestSummary {
        path: format!("/v1/chat/completions#{tag}"),
        slot,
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

/// The start the route reports (TG1b-2): its ONE clock read of the start, the
/// path the request came in on, the served model's name, the cap on new tokens
/// and the replica's slot count.
fn start_of(started_unix_s: f64, max_tokens: Option<u32>, total: u32) -> TurnStart {
    TurnStart {
        started_unix_s,
        path: "/v1/chat/completions",
        model: Arc::from("tg1b2"),
        max_tokens,
        total,
        figures: std::sync::Arc::default(),
    }
}

/// A model resident on one card, with one replica at a fresh generation, and
/// that generation (the `resident` of `tests/records_tm8_store.rs`).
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

/// The same model over TWO replicas of one placement, for the per-replica test
/// (T11): `resident`'s books with one more engine beside the first, each on a
/// process of its own (the invariant `DuplicatePid` refuses two replicas on one
/// pid).
fn resident_two(driver: &mut Driver) -> (ModelId, [ReplicaId; 2], Generation) {
    let core = driver.core_mut();
    let model = core.next_model();
    let first = core.next_replica();
    let second = core.next_replica();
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
    for (replica, pid) in [(first, 4242u32), (second, 4243)] {
        core.replicas.insert(
            replica,
            Replica {
                model,
                state: ReplicaState::Resident {
                    placement: Some(placement),
                    generation,
                    pid: Some(pid),
                    draining: None,
                    drain_deadline: None,
                },
                ram_need: Need::Unmeasured,
                size_bytes: None,
                cards: None,
            },
        );
    }
    core.models.insert(
        model,
        Model {
            active: Some(placement),
            ..Model::new("m".to_string(), vec![first, second], vec![placement])
        },
    );
    core.residents.push(model);
    core.current = Some(model);
    (model, [first, second], generation)
}

/// A turn granted to `replica` on `generation` (the `running` of
/// `tests/records_tm8_store.rs`).
fn running(core: &mut Core, model: ModelId, replica: ReplicaId, generation: Generation) -> TurnId {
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

/// `N` request turns granted to the one resident replica, counted the way
/// `tests/records_tm8_store.rs`'s `two_granted` counts them: `running`,
/// `running_by` and `in_flight` all say what the turns say, which is what the
/// invariant check reads after every event.
fn granted<const N: usize>(
    driver: &mut Driver,
    model: ModelId,
    replica: ReplicaId,
    generation: Generation,
) -> [TurnId; N] {
    let mut turns = [TurnId::default(); N];
    for turn in &mut turns {
        *turn = running(driver.core_mut(), model, replica, generation);
    }
    let counted = u64::try_from(N).unwrap_or(0);
    driver.core_mut().running = counted;
    driver.core_mut().running_by.insert(model, counted);
    driver.core_mut().in_flight.insert(replica, counted);
    turns
}

/// The model's history rows, newest last (the `history` of
/// `tests/records_tm8_store.rs`).
fn history(driver: &Driver, model: ModelId) -> Vec<flowtilla_router::api::RequestRecord> {
    driver
        .core()
        .history
        .get(&model)
        .map_or_else(Vec::new, |records| records.iter().cloned().collect())
}

/// A `GET /slots` (no `?model=`): the core's answer, the replicas to ask and
/// their tags (the `slots` of `tests/views.rs`).
fn slots(driver: &mut Driver) -> Vec<SlotTarget> {
    let effects = driver.step(Event::Views(Views::Slots));
    match effects.as_slice() {
        [Effect::Reply(Reply::Slots(rows))] => rows.clone(),
        other => panic!("the core did not answer the slots read with one Slots reply: {other:?}"),
    }
}

/// One replica's row of a `/slots` read.
fn row_of(rows: &[SlotTarget], replica: ReplicaId) -> SlotTarget {
    rows.iter()
        .find(|row| row.replica == replica)
        .cloned()
        .unwrap_or_else(|| panic!("the read lists no row for replica {replica:?}: {rows:?}"))
}

/// What a `/slots` read says about one turn: whether it lists it at all, and the
/// slot it shows it holding (`None` where the read lists the turn with no slot).
fn shown(row: &SlotTarget, turn: TurnId) -> (bool, Option<u32>) {
    row.live
        .iter()
        .find(|live| live.turn == turn)
        .map_or((false, None), |live| (true, live.live.slot))
}

/// T1: a `TurnStarted` on a running request takes the lowest free slot, and the
/// read carries the start the route sent, bit for bit.
///
/// The property: `SlotTarget.live` holds exactly that turn, its slot is `Some(0)`
/// on an empty table, and `started_unix_s` is the sent one to the bit while
/// `path`, `model` and `max_tokens` are the sent ones.
#[test]
fn t1_a_turn_started_on_a_running_request_takes_the_lowest_free_slot() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [turn] = granted(&mut driver, model, replica, generation);
    let sent = TurnStart {
        started_unix_s: 1_700_000_011.25,
        path: "/v1/chat/completions",
        model: Arc::from("served"),
        max_tokens: Some(7),
        total: 4,
        figures: std::sync::Arc::default(),
    };
    driver.step(Event::TurnStarted {
        turn,
        start: sent.clone(),
    });
    let row = row_of(&slots(&mut driver), replica);
    assert_eq!(
        row.live.len(),
        1,
        "T1: the read lists exactly the started turn: {:?}",
        row.live
    );
    let live: &LiveTurn = &row.live[0];
    assert_eq!(live.turn, turn, "T1: the row names the started turn");
    assert_eq!(live.live.slot, Some(0), "T1: an empty table's lowest free slot is 0");
    assert_eq!(
        live.live.start.started_unix_s.to_bits(),
        sent.started_unix_s.to_bits(),
        "T1: the start's clock read is kept bit for bit"
    );
    assert_eq!(live.live.start.path, sent.path, "T1: the row carries the sent path");
    assert_eq!(live.live.start.model, sent.model, "T1: the row carries the sent model");
    assert_eq!(
        live.live.start.max_tokens, sent.max_tokens,
        "T1: the row carries the sent cap on new tokens"
    );
}

/// T2: a `TurnStarted` for a turn that already ended is ignored - the turn is
/// `Left` by then, so it takes no start and lists nowhere.
///
/// The property: no live row, and the turn's `live` is still `None`.
#[test]
fn t2_a_turn_started_for_a_turn_that_already_ended_is_ignored() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [turn] = granted(&mut driver, model, replica, generation);
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(reported(2, None))),
    });
    driver.step(Event::TurnStarted {
        turn,
        start: start_of(100.0, None, 4),
    });
    let row = row_of(&slots(&mut driver), replica);
    assert!(
        row.live.is_empty(),
        "T2: a turn that ended lists no live row: {:?}",
        row.live
    );
    assert_eq!(
        driver.core().turns.get(&turn).and_then(|entry| entry.live.clone()),
        None,
        "T2: the ended turn took no start"
    );
}

/// T3: a `TurnStarted` for a turn id the core never saw creates no entry.
///
/// The property: `core.turns` does not contain the id afterwards, and the turn
/// that does stand is unchanged.
#[test]
fn t3_a_turn_started_for_an_unknown_turn_creates_no_entry() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [turn] = granted(&mut driver, model, replica, generation);
    let unknown = TurnId(9999);
    driver.step(Event::TurnStarted {
        turn: unknown,
        start: start_of(100.0, None, 4),
    });
    assert!(
        !driver.core().turns.contains_key(&unknown),
        "T3: an unknown turn's start creates no entry"
    );
    assert_eq!(
        driver.core().turns.get(&turn).and_then(|entry| entry.live.clone()),
        None,
        "T3: the report for another id changes no turn that stands"
    );
}

/// T4: two `TurnStarted` for one turn - the first stands.
///
/// The property: the live entry keeps the FIRST start's clock read, cap and slot.
#[test]
fn t4_a_second_turn_started_for_one_turn_leaves_the_first_standing() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [turn] = granted(&mut driver, model, replica, generation);
    let first = start_of(100.0, Some(3), 4);
    driver.step(Event::TurnStarted {
        turn,
        start: first.clone(),
    });
    driver.step(Event::TurnStarted {
        turn,
        start: start_of(900.0, None, 2),
    });
    let live = driver.core().turns.get(&turn).and_then(|entry| entry.live.clone());
    let Some(live) = live else {
        panic!("T4: the first report took a start");
    };
    assert_eq!(
        live.start.started_unix_s.to_bits(),
        first.started_unix_s.to_bits(),
        "T4: the second report does not move the start's clock read"
    );
    assert_eq!(
        live.start.max_tokens, first.max_tokens,
        "T4: the second report does not move the cap"
    );
    assert_eq!(live.slot, Some(0), "T4: the slot the first report took stands");
}

/// T5: `total = 2` with three running turns started in order - the first two
/// take `Some(0)` and `Some(1)`, the third takes `None` because every index is
/// held.
///
/// The property: slots `Some(0)`, `Some(1)`, `None`, in the order they started.
#[test]
fn t5_the_lowest_free_slot_is_taken_and_none_when_every_index_is_held() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [a, b, c] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: a,
        start: start_of(100.0, None, 2),
    });
    driver.step(Event::TurnStarted {
        turn: b,
        start: start_of(101.0, None, 2),
    });
    driver.step(Event::TurnStarted {
        turn: c,
        start: start_of(102.0, None, 2),
    });
    let row = row_of(&slots(&mut driver), replica);
    assert_eq!(shown(&row, a), (true, Some(0)), "T5: a took the lowest free slot");
    assert_eq!(shown(&row, b), (true, Some(1)), "T5: b took the next lowest");
    assert_eq!(
        shown(&row, c),
        (true, None),
        "T5: c took no slot, every index below its total is held"
    );
}

/// T6: continuing T5's shape, `a` ends with a summary - the slot it held is free,
/// so `c` (the only one that took no slot) re-asks and takes `Some(0)`, while `b`
/// keeps the `Some(1)` it was given (sticky).
///
/// The property: `c` shows `Some(0)`, `b` shows `Some(1)`, and `a` lists nowhere.
#[test]
fn t6_a_finished_turn_frees_its_slot_for_the_oldest_that_took_none() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [a, b, c] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: a,
        start: start_of(100.0, None, 2),
    });
    driver.step(Event::TurnStarted {
        turn: b,
        start: start_of(101.0, None, 2),
    });
    driver.step(Event::TurnStarted {
        turn: c,
        start: start_of(102.0, None, 2),
    });
    driver.step(Event::RequestEnded {
        turn: a,
        replica,
        generation,
        summary: Some(Box::new(reported(6, Some(99)))),
    });
    let row = row_of(&slots(&mut driver), replica);
    assert_eq!(
        shown(&row, c),
        (true, Some(0)),
        "T6: the freed lowest slot is reused by the turn that took no slot"
    );
    assert_eq!(
        shown(&row, b),
        (true, Some(1)),
        "T6: a slot a running turn holds is sticky"
    );
    assert_eq!(
        shown(&row, a),
        (false, None),
        "T6: the turn that ended lists no live row"
    );
}

/// T7: the record's slot is the live entry's, whatever the route's summary said -
/// a turn holding `Some(1)` ends with a summary whose `slot` is `None`, and the
/// stored record carries `Some(1)`.
///
/// The property: the stored record's `summary.slot` is `Some(1)`.
#[test]
fn t7_the_records_slot_is_the_live_one_whatever_the_summary_said() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [a, b] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: a,
        start: start_of(100.0, None, 2),
    });
    driver.step(Event::TurnStarted {
        turn: b,
        start: start_of(101.0, None, 2),
    });
    driver.step(Event::RequestEnded {
        turn: b,
        replica,
        generation,
        summary: Some(Box::new(reported(7, None))),
    });
    let records = history(&driver, model);
    assert_eq!(
        records.len(),
        1,
        "T7: one record for the one request that ended: {records:?}"
    );
    assert_eq!(records[0].turn, b, "T7: the record names the turn that held the slot");
    assert_eq!(
        records[0].summary.as_ref().and_then(|summary| summary.slot),
        Some(1),
        "T7: the record's slot is the live entry's, not the summary's `None`"
    );
}

/// T8: a turn that ends with NO `TurnStarted` - granted, never started - stores
/// no slot, even where the route's summary said `Some(5)`.
///
/// The property: the stored record's `summary.slot` is `None`.
#[test]
fn t8_a_turn_that_never_started_stores_no_slot() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [turn] = granted(&mut driver, model, replica, generation);
    driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(reported(8, Some(5)))),
    });
    let records = history(&driver, model);
    assert_eq!(records.len(), 1, "T8: one record for the one request: {records:?}");
    assert_eq!(
        records[0].summary.as_ref().and_then(|summary| summary.slot),
        None,
        "T8: Python never assigned a slot to a request that never started"
    );
}

/// T9: the read's order - two live turns with the SAME `started_unix_s` list in
/// turn-id order, and a later-started turn with a lower id lists after an
/// earlier-started one.
///
/// The property: the rows are `[c, a, b]` - `c` first on its earlier start, then
/// `a` and `b` on their shared start in turn-id order.
#[test]
fn t9_live_rows_are_ordered_by_start_then_turn_id() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [a, b, c] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: b,
        start: start_of(100.0, None, 4),
    });
    driver.step(Event::TurnStarted {
        turn: a,
        start: start_of(100.0, None, 4),
    });
    driver.step(Event::TurnStarted {
        turn: c,
        start: start_of(50.0, None, 4),
    });
    let row = row_of(&slots(&mut driver), replica);
    let turns: Vec<TurnId> = row.live.iter().map(|live| live.turn).collect();
    assert_eq!(
        turns,
        vec![c, a, b],
        "T9: the earlier start first, then the shared start in turn-id order"
    );
}

/// T10: a granted turn with no `TurnStarted` counts in `SlotTarget.in_flight`
/// and has no `LiveTurn`.
///
/// The property: `in_flight` is the granted count, and `live` lists only the
/// turn the route reported.
#[test]
fn t10_a_granted_turn_with_no_turn_started_counts_in_flight_and_lists_nowhere() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [started, quiet] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: started,
        start: start_of(100.0, None, 4),
    });
    let row = row_of(&slots(&mut driver), replica);
    assert_eq!(row.in_flight, 2, "T10: the in-flight count is the granted turns'");
    let turns: Vec<TurnId> = row.live.iter().map(|live| live.turn).collect();
    assert_eq!(turns, vec![started], "T10: the turn with no start lists no LiveTurn");
    assert_eq!(
        driver.core().turns.get(&quiet).and_then(|entry| entry.live.clone()),
        None,
        "T10: the turn that never started carries no live entry"
    );
}

/// T11: slots are per replica - two replicas of one model, one running turn each,
/// and both take `Some(0)`.
///
/// The property: each replica's row lists its own turn at slot `Some(0)`, and no
/// row lists the other replica's turn.
#[test]
fn t11_slots_are_per_replica() {
    let mut driver = Driver::new(Config::default());
    let (model, replicas, generation) = resident_two(&mut driver);
    let a = running(driver.core_mut(), model, replicas[0], generation);
    let b = running(driver.core_mut(), model, replicas[1], generation);
    driver.core_mut().running = 2;
    driver.core_mut().running_by.insert(model, 2);
    driver.core_mut().in_flight.insert(replicas[0], 1);
    driver.core_mut().in_flight.insert(replicas[1], 1);
    driver.step(Event::TurnStarted {
        turn: a,
        start: start_of(100.0, None, 4),
    });
    driver.step(Event::TurnStarted {
        turn: b,
        start: start_of(100.0, None, 4),
    });
    let rows = slots(&mut driver);
    assert_eq!(
        shown(&row_of(&rows, replicas[0]), a),
        (true, Some(0)),
        "T11: the first replica's turn takes its own table's lowest free slot"
    );
    assert_eq!(
        shown(&row_of(&rows, replicas[1]), b),
        (true, Some(0)),
        "T11: the second replica's turn takes its own table's lowest free slot"
    );
    assert_eq!(
        row_of(&rows, replicas[0]).live.len(),
        1,
        "T11: the first replica lists only its own turn"
    );
    assert_eq!(
        row_of(&rows, replicas[1]).live.len(),
        1,
        "T11: the second replica lists only its own turn"
    );
}

/// T12: a turn's live entry only lives while the turn runs (TG1b-2): the turn's
/// own end (`schedule::on_leave`) takes the entry in the same step it frees the
/// slot, so a turn that is not `Running` and carries one is the stale entry the
/// invariant names - a slot no request runs in.
///
/// The property: a `Left` turn with a live entry fails the check with
/// [`Violation::LiveOnTurnNotRunning`], and with the entry taken the check is
/// content.
#[test]
fn the_live_entry_lives_only_while_the_turn_runs() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [_running] = granted(&mut driver, model, replica, generation);
    let turn = driver.core_mut().next_turn();
    driver.core_mut().turns.insert(
        turn,
        Turn {
            model,
            kind: TurnKind::Request,
            holds: false,
            own_generation: false,
            state: TurnState::Left,
            error: None,
            session: None,
            prefix: String::new(),
            live: Some(TurnLive {
                start: start_of(100.0, None, 4),
                slot: Some(0),
            }),
        },
    );
    assert_eq!(
        flowtilla_router::core::invariants::check(driver.core()),
        Err(Violation::LiveOnTurnNotRunning { turn }),
        "T12: a turn that is not Running carries no live entry"
    );
    if let Some(entry) = driver.core_mut().turns.get_mut(&turn) {
        entry.live = None;
    }
    assert_eq!(
        flowtilla_router::core::invariants::check(driver.core()),
        Ok(()),
        "T12: with the live entry gone the check is content"
    );
}

/// T13: a `/slots` read saw the engine's row for a running request, and that row
/// is not the one the router's own table gave it (TG1b-2 run (ii)).
///
/// The property: the read shows the turn at the engine's row - `Some(2)`, over
/// the `Some(0)` the router's own slot table gave it - and the other running turn
/// keeps the slot it holds.
///
/// Python: `st["slot"] = owners[thread]` (`basalt @ 0db0a4faa serve/service.py`
/// 1110-1113) - the engine's slot table names its owner, and that row is what the
/// request runs in.
#[test]
fn t13_a_slot_seen_for_a_live_turn_sets_its_live_slot() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [a, b] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: a,
        start: start_of(100.0, None, 4),
    });
    driver.step(Event::TurnStarted {
        turn: b,
        start: start_of(101.0, None, 4),
    });
    driver.step(Event::SlotSeen { turn: a, slot: 2 });
    let row = row_of(&slots(&mut driver), replica);
    assert_eq!(
        shown(&row, a),
        (true, Some(2)),
        "T13: the engine's row is the turn's slot, over the 0 the table gave it"
    );
    assert_eq!(
        shown(&row, b),
        (true, Some(1)),
        "T13: the other running turn keeps the slot it holds"
    );
}

/// T14: the record the turn leaves when it ends carries the slot the read saw,
/// not the one the route's summary said and not the sticky one.
///
/// The property: the stored record's `summary.slot` is `Some(3)` - the engine's
/// row - where the summary said `None`.
///
/// Python: the history row's `slot` is `st["slot"]` (`basalt @ 0db0a4faa
/// serve/service.py` 2326), which the engine's `slot_table` wrote (1110-1113).
#[test]
fn t14_the_record_carries_the_slot_a_read_saw_when_the_turn_ends() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [a, b] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: a,
        start: start_of(100.0, None, 4),
    });
    driver.step(Event::TurnStarted {
        turn: b,
        start: start_of(101.0, None, 4),
    });
    driver.step(Event::SlotSeen { turn: a, slot: 3 });
    driver.step(Event::RequestEnded {
        turn: a,
        replica,
        generation,
        summary: Some(Box::new(reported(14, None))),
    });
    let records = history(&driver, model);
    assert_eq!(
        records.len(),
        1,
        "T14: one record for the one request that ended: {records:?}"
    );
    assert_eq!(records[0].turn, a, "T14: the record names the turn that ended");
    assert_eq!(
        records[0].summary.as_ref().and_then(|summary| summary.slot),
        Some(3),
        "T14: the record carries the engine's row, not the summary's `None`"
    );
}

/// T15: with no read to answer, the record keeps the slot the router's own table
/// gave the turn - the sticky one, held to its end.
///
/// The property: the stored record's `summary.slot` is `Some(1)`, where the
/// summary said `Some(99)`.
///
/// Python: `_slot_of` keeps the request's slot to its end and the row re-asks it
/// (`basalt @ 0db0a4faa serve/service.py` 1659-1667, 2326).
#[test]
fn t15_without_a_slot_seen_the_record_keeps_the_sticky_slot() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [a, b] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: a,
        start: start_of(100.0, None, 4),
    });
    driver.step(Event::TurnStarted {
        turn: b,
        start: start_of(101.0, None, 4),
    });
    driver.step(Event::RequestEnded {
        turn: b,
        replica,
        generation,
        summary: Some(Box::new(reported(15, Some(99)))),
    });
    let records = history(&driver, model);
    assert_eq!(
        records.len(),
        1,
        "T15: one record for the one request that ended: {records:?}"
    );
    assert_eq!(
        records[0].summary.as_ref().and_then(|summary| summary.slot),
        Some(1),
        "T15: no read saw a row, so the sticky slot stands"
    );
}

/// T16: a `/slots` read for a turn that cannot take a row changes nothing - an id
/// the core never saw, one that already ended, and one that is running but never
/// took a start (no live entry to write to).
///
/// The property: no entry is created for the unknown id, neither of the other two
/// turns carries a live entry afterwards, and the turn that DID take a start still
/// shows the slot it was given.
#[test]
fn t16_a_slot_seen_for_a_turn_that_cannot_take_one_changes_nothing() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);
    let [started, quiet, spent] = granted(&mut driver, model, replica, generation);
    driver.step(Event::TurnStarted {
        turn: started,
        start: start_of(100.0, None, 4),
    });
    driver.step(Event::RequestEnded {
        turn: spent,
        replica,
        generation,
        summary: Some(Box::new(reported(16, None))),
    });
    let unknown = TurnId(9999);
    driver.step(Event::SlotSeen { turn: unknown, slot: 3 });
    driver.step(Event::SlotSeen { turn: spent, slot: 3 });
    driver.step(Event::SlotSeen { turn: quiet, slot: 3 });
    assert!(
        !driver.core().turns.contains_key(&unknown),
        "T16: an unknown turn's row creates no entry"
    );
    assert_eq!(
        driver.core().turns.get(&spent).and_then(|entry| entry.live.clone()),
        None,
        "T16: a turn that ended takes no row"
    );
    assert_eq!(
        driver.core().turns.get(&quiet).and_then(|entry| entry.live.clone()),
        None,
        "T16: a running turn that never started has no live entry to write to"
    );
    let row = row_of(&slots(&mut driver), replica);
    assert_eq!(
        shown(&row, started),
        (true, Some(0)),
        "T16: the turn that did take a start keeps its own slot"
    );
}
