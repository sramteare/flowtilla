//! TM10b-2a fix run R (lane A): the router side of the review fixes - a totals
//! reset waits for the file's outcome, and the accounted generation is the
//! replica's generation now.
//!
//! Python: a request settling accounts itself under `status_lock`
//! (`basalt @ 0db0a4faa serve/service.py` 2283-2337: `requests_done += 1` at
//! 2304, the totals at 2305-2308, `_save_totals` at 2309, the history row
//! `f"r_{account.requests_done:04d}"` at 2325, `_note_best` at 2337), and
//! `/api/totals-reset` resets the FILE first and zeroes `requests_done` only
//! when that did not raise, all under the same lock (`serve/handler.py`
//! 737-742). So a request that settles during a reset waits on the lock and
//! then numbers from 1 (reset ok) or from N+1 (reset raised), and two resets
//! run one after the other. The generation a settle is accounted on is the
//! engine's generation NOW, not the one it was served on
//! (`serve/service.py` 1265-1270, `_drop_stale_best` reads `engine.gen`).
//!
//! Every test drives the real `Core` through `flowtilla_router::driver::Driver`,
//! the way `tests/accounting_tm10b2a.rs` does. The helpers below are that file's
//! helpers, copied (test files do not import from each other).

use flowtilla_router::api::RequestSummary;
use flowtilla_router::bounds::{HISTORY_LIMIT, TOTALS_RESET_DEADLINE};
use flowtilla_router::core::state::{Config, Model, Placement, Replica};
use flowtilla_router::core::types::{
    Effect, Event, Generation, ModelId, Need, ReplicaId, ReplicaState, RequestRecord, Turn, TurnId, TurnKind, TurnState,
};
use flowtilla_router::driver::Driver;

/// The summary the route reports, every field set to a value no default has, so
/// a stored summary equal to this one is exactly the reported one (the keys are
/// the history row's, `basalt @ 0db0a4faa serve/service.py` 2325-2337).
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

/// A model resident on one card, with one replica at a fresh generation, and
/// that generation (the pattern of `tests/accounting_tm10b2a.rs`'s `resident`).
/// The turn counter is run far past any number a case accounts, so a row
/// rendered from a turn's id can never be mistaken for an accounted number.
fn resident(driver: &mut Driver) -> (ModelId, ReplicaId, Generation) {
    let core = driver.core_mut();
    for _ in 0..1_000 {
        let _ = core.next_turn();
    }
    let model = core.next_model();
    let replica = core.next_replica();
    let generation = core.next_generation();
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(std::collections::BTreeSet::from([0u32])),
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
            ..Model::new("acct".to_string(), vec![replica], vec![placement])
        },
    );
    core.residents.push(model);
    core.current = Some(model);
    (model, replica, generation)
}

/// The replica of a resident model, moved to `generation` on the same placement
/// (the engine restarted under a newer generation).
fn move_replica_to(driver: &mut Driver, replica: ReplicaId, generation: Generation) {
    let core = driver.core_mut();
    let placement = match core.replicas.get(&replica) {
        Some(Replica {
            state: ReplicaState::Resident { placement, .. },
            ..
        }) => *placement,
        Some(_) => panic!("the replica is resident"),
        None => panic!("the replica stands"),
    };
    if let Some(at) = core.replicas.get_mut(&replica) {
        at.state = ReplicaState::Resident {
            placement,
            generation,
            pid: Some(4242),
            draining: None,
            drain_deadline: None,
        };
    }
}

/// A request turn granted to `replica` on `generation`, counted the way
/// `tests/accounting_tm10b2a.rs` counts it, so the invariant checker's counters
/// agree.
fn grant(driver: &mut Driver, model: ModelId, replica: ReplicaId, generation: Generation) -> TurnId {
    let core = driver.core_mut();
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
    core.running += 1;
    *core.running_by.entry(model).or_insert(0) += 1;
    *core.in_flight.entry(replica).or_insert(0) += 1;
    turn
}

/// One request ends and its summary stores: the turn leaves on its own lease.
/// Returns the turn and what that end emitted.
fn settle(driver: &mut Driver, model: ModelId, replica: ReplicaId, generation: Generation) -> (TurnId, Vec<Effect>) {
    let turn = grant(driver, model, replica, generation);
    let effects = driver.step(Event::RequestEnded {
        turn,
        replica,
        generation,
        summary: Some(Box::new(reported())),
    });
    (turn, effects)
}

/// The model's history records, oldest first, as a `Vec` the assertions index;
/// empty where the model has no history.
fn records_of(driver: &Driver, model: ModelId) -> Vec<RequestRecord> {
    driver
        .core()
        .history
        .get(&model)
        .map(|records| records.iter().cloned().collect())
        .unwrap_or_default()
}

/// The model's accounted count.
fn requests_done(driver: &Driver, model: ModelId) -> u64 {
    match driver.core().models.get(&model) {
        Some(entry) => entry.requests_done,
        None => 0,
    }
}

/// What a step emitted that the accounting seam sees, in emission order.
#[derive(Debug, PartialEq)]
enum Seen {
    /// `Effect::RequestAccounted`: its number and the generation it carries.
    Request {
        /// The number taken.
        number: u64,
        /// The generation the accounting carries.
        generation: Option<Generation>,
    },
    /// `Effect::TotalsReset`: the model's name and the route's ticket.
    Reset {
        /// The model's name.
        model: String,
        /// The route's ticket.
        ticket: u64,
    },
    /// `Effect::Log`: the line.
    Log(String),
}

/// The effects that matter to accounting, in emission order. Every `Effect`
/// variant is named: a wildcard would also swallow any variant added later
/// (`clippy::wildcard_enum_match_arm`).
fn seen(effects: &[Effect]) -> Vec<Seen> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::RequestAccounted { number, generation, .. } => Some(Seen::Request {
                number: *number,
                generation: *generation,
            }),
            Effect::TotalsReset { model, ticket } => Some(Seen::Reset {
                model: model.clone(),
                ticket: *ticket,
            }),
            Effect::Log { line } => Some(Seen::Log(line.clone())),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::SwapNote(_) => None,
        })
        .collect()
}

/// The accounted numbers, in emission order.
fn numbers(effects: &[Effect]) -> Vec<u64> {
    seen(effects)
        .into_iter()
        .filter_map(|effect| match effect {
            Seen::Request { number, .. } => Some(number),
            Seen::Reset { .. } | Seen::Log(_) => None,
        })
        .collect()
}

/// The generations the accounted effects carry, in emission order.
fn generations(effects: &[Effect]) -> Vec<Option<Generation>> {
    seen(effects)
        .into_iter()
        .filter_map(|effect| match effect {
            Seen::Request { generation, .. } => Some(generation),
            Seen::Reset { .. } | Seen::Log(_) => None,
        })
        .collect()
}

/// The totals resets, as `(model name, ticket)`, in emission order.
fn resets(effects: &[Effect]) -> Vec<(String, u64)> {
    seen(effects)
        .into_iter()
        .filter_map(|effect| match effect {
            Seen::Reset { model, ticket } => Some((model, ticket)),
            Seen::Request { .. } | Seen::Log(_) => None,
        })
        .collect()
}

/// The logged lines, in emission order.
fn logs(effects: &[Effect]) -> Vec<String> {
    seen(effects)
        .into_iter()
        .filter_map(|effect| match effect {
            Seen::Log(line) => Some(line),
            Seen::Request { .. } | Seen::Reset { .. } => None,
        })
        .collect()
}

/// True where the numbers ascend by one from `first`.
fn ascending_by_one(numbers: &[u64], first: u64) -> bool {
    numbers
        .iter()
        .enumerate()
        .all(|(index, number)| *number == first + index as u64)
}

/// Python: adapted - a file reset that RAISED leaves `requests_done` alone
/// (`basalt @ 0db0a4faa serve/handler.py` 737-742: the zeros are written only
/// after `totals_reset_file` did not raise), so a request that settles after
/// the outcome is `N+1`, not 1.
///
/// The property: three accounted requests (1, 2, 3), a reset, `ok: false`, then
/// a fourth request - it is number 4 and `requests_done` is 4.
#[test]
fn a_failed_reset_keeps_the_count_and_the_next_request_takes_the_next_number() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    for _ in 0..3 {
        settle(&mut driver, model, replica, generation);
    }
    assert_eq!(requests_done(&driver, model), 3, "three accounted");

    let reset = driver.step(Event::TotalsReset { model, ticket: 7 });
    assert_eq!(resets(&reset), vec![("acct".to_string(), 7u64)], "the reset goes out");
    assert_eq!(
        requests_done(&driver, model),
        3,
        "the reset does NOT zero the count: it waits for the file's outcome"
    );

    let outcome = driver.step(Event::TotalsResetDone { ticket: 7, ok: false });
    assert!(
        numbers(&outcome).is_empty(),
        "a failed reset numbers nothing of its own: {outcome:?}"
    );
    assert_eq!(requests_done(&driver, model), 3, "the count is kept: {outcome:?}");

    let (fourth, _) = settle(&mut driver, model, replica, generation);
    let records = records_of(&driver, model);
    assert_eq!(
        records
            .iter()
            .find(|record| record.turn == fourth)
            .and_then(|r| r.number),
        Some(4),
        "the fourth request is number 4: {records:?}"
    );
    assert_eq!(requests_done(&driver, model), 4, "the count carries on: 4");
}

/// Python: adapted - a file reset that SUCCEEDED zeroes `requests_done`
/// (`basalt @ 0db0a4faa serve/handler.py` 739-740), so the next request is
/// `r_0001` again.
///
/// The property: three accounted requests (1, 2, 3), a reset, `ok: true`, then a
/// fourth request - it is number 1 and `requests_done` is 1.
#[test]
fn an_ok_reset_zeroes_the_count_and_the_next_request_is_one_again() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    for _ in 0..3 {
        settle(&mut driver, model, replica, generation);
    }
    assert_eq!(requests_done(&driver, model), 3, "three accounted");

    let reset = driver.step(Event::TotalsReset { model, ticket: 7 });
    assert_eq!(resets(&reset), vec![("acct".to_string(), 7u64)], "the reset goes out");
    assert_eq!(
        requests_done(&driver, model),
        3,
        "the reset does NOT zero the count yet: the file comes first"
    );

    let outcome = driver.step(Event::TotalsResetDone { ticket: 7, ok: true });
    assert!(numbers(&outcome).is_empty(), "the outcome numbers nothing of its own");
    assert_eq!(requests_done(&driver, model), 0, "the ok outcome zeroes the count");

    let (fourth, _) = settle(&mut driver, model, replica, generation);
    let records = records_of(&driver, model);
    assert_eq!(
        records
            .iter()
            .find(|record| record.turn == fourth)
            .and_then(|r| r.number),
        Some(1),
        "the fourth request is number 1 again: {records:?}"
    );
    assert_eq!(requests_done(&driver, model), 1, "the count starts at 1");
}

/// Python: adapted - a request that settles while a reset runs waits on
/// `status_lock` (`basalt @ 0db0a4faa serve/service.py` 2284) and then numbers
/// from 1, because the file reset succeeded.
///
/// The property: a summary stored mid-reset emits nothing and stores unnumbered;
/// `ok: true` then numbers it 1 and emits `RequestAccounted` 1.
#[test]
fn a_summary_stored_mid_reset_emits_nothing_until_an_ok_outcome_numbers_it_one() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    for _ in 0..2 {
        settle(&mut driver, model, replica, generation);
    }
    driver.step(Event::TotalsReset { model, ticket: 5 });

    let (mid, mid_effects) = settle(&mut driver, model, replica, generation);
    assert!(
        seen(&mid_effects).is_empty(),
        "a summary stored mid-reset emits nothing: {mid_effects:?}"
    );
    let records = records_of(&driver, model);
    assert_eq!(
        records.iter().find(|record| record.turn == mid).and_then(|r| r.number),
        None,
        "the record stands, unnumbered: {records:?}"
    );
    assert_eq!(requests_done(&driver, model), 2, "no number is taken yet");

    let outcome = driver.step(Event::TotalsResetDone { ticket: 5, ok: true });
    assert_eq!(numbers(&outcome), vec![1u64], "the held settle is number 1");
    assert_eq!(requests_done(&driver, model), 1, "the count was zeroed, then 1");
    let records = records_of(&driver, model);
    assert_eq!(
        records.iter().find(|record| record.turn == mid).and_then(|r| r.number),
        Some(1),
        "the record takes the number: {records:?}"
    );
}

/// Python: adapted - a request that settles while a reset runs waits on
/// `status_lock` (`basalt @ 0db0a4faa serve/service.py` 2284) and then numbers
/// from N+1, because the file reset raised.
///
/// The property: a summary stored mid-reset emits nothing and stores unnumbered;
/// `ok: false` then numbers it N+1 (3 here) and emits `RequestAccounted` 3.
#[test]
fn a_summary_stored_mid_reset_emits_nothing_until_a_failed_outcome_numbers_it_next() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    for _ in 0..2 {
        settle(&mut driver, model, replica, generation);
    }
    driver.step(Event::TotalsReset { model, ticket: 5 });

    let (mid, mid_effects) = settle(&mut driver, model, replica, generation);
    assert!(
        seen(&mid_effects).is_empty(),
        "a summary stored mid-reset emits nothing"
    );
    assert_eq!(requests_done(&driver, model), 2, "no number is taken yet");

    let outcome = driver.step(Event::TotalsResetDone { ticket: 5, ok: false });
    assert_eq!(numbers(&outcome), vec![3u64], "the held settle is N+1");
    assert_eq!(requests_done(&driver, model), 3, "the count was kept, then 3");
    let records = records_of(&driver, model);
    assert_eq!(
        records.iter().find(|record| record.turn == mid).and_then(|r| r.number),
        Some(3),
        "the record takes the number: {records:?}"
    );
}

/// Python: adapted - the lock serializes the resets, so a second
/// `/api/totals-reset` that arrives while one runs waits (`basalt @ 0db0a4faa
/// serve/handler.py` 737: `with shown.status_lock`).
///
/// The property: reset t1 emits exactly one `Effect::TotalsReset` (t1); reset t2
/// emits nothing; `done(t1, ok: true)` then emits the held request's
/// `RequestAccounted` FIRST and the `TotalsReset` of t2 after it.
#[test]
fn a_second_reset_queues_behind_the_first_and_comes_out_with_the_outcome() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    let first = driver.step(Event::TotalsReset { model, ticket: 11 });
    assert_eq!(
        resets(&first),
        vec![("acct".to_string(), 11u64)],
        "exactly one reset effect, for t1"
    );

    settle(&mut driver, model, replica, generation);

    let second = driver.step(Event::TotalsReset { model, ticket: 22 });
    assert!(seen(&second).is_empty(), "a queued reset emits nothing now: {second:?}");
    assert_eq!(
        driver
            .core()
            .totals_resets
            .get(&model)
            .map(|state| state.queued.iter().copied().collect::<Vec<u64>>()),
        Some(vec![22u64]),
        "t2 waits on the queue"
    );

    let outcome = driver.step(Event::TotalsResetDone { ticket: 11, ok: true });
    assert_eq!(
        seen(&outcome),
        vec![
            Seen::Request {
                number: 1,
                generation: Some(generation),
            },
            Seen::Reset {
                model: "acct".to_string(),
                ticket: 22,
            },
        ],
        "the held settle is accounted first, then t2's reset goes out"
    );
    assert_eq!(requests_done(&driver, model), 1, "the count was zeroed, then 1");
    assert_eq!(
        driver.core().totals_resets.get(&model).map(|state| state.running.0),
        Some(22),
        "t2 is the running reset now"
    );
}

/// Python: adapted - the router's own bound on a reset that never answers. The
/// sweep ends it as a failed reset would (`basalt @ 0db0a4faa
/// serve/handler.py` 737-742: nothing below the raise runs, so the count is
/// kept), and a late outcome for that ticket names no running reset
/// (`serve/service.py` 1265-1270 reads the generation NOW, likewise an answer
/// that arrives after the reset is over changes nothing).
///
/// The property: past `TOTALS_RESET_DEADLINE` the reset ends as failed - the
/// held settle is numbered N+1, the count is kept, one line names the ticket -
/// and a late `TotalsResetDone { ok: true }` is ignored: one line, no number,
/// the count still kept.
#[test]
fn the_sweep_ends_a_pending_reset_as_failed_and_a_late_outcome_is_ignored() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    for _ in 0..2 {
        settle(&mut driver, model, replica, generation);
    }
    driver.step(Event::TotalsReset { model, ticket: 7 });
    let (mid, _) = settle(&mut driver, model, replica, generation);

    let swept = driver.advance_to_next_deadline();
    assert_eq!(
        numbers(&swept),
        vec![3u64],
        "the held settle is numbered as a failed reset would: {swept:?}"
    );
    let named = logs(&swept);
    assert_eq!(named.len(), 1, "one line names the ticket: {named:?}");
    assert!(named[0].contains('7'), "the line names ticket 7: {named:?}");
    assert_eq!(requests_done(&driver, model), 3, "the count is kept: {swept:?}");
    assert!(
        driver.core().totals_resets.is_empty(),
        "the sweep left the model's entry: {:?}",
        driver.core().totals_resets
    );

    let late = driver.step(Event::TotalsResetDone { ticket: 7, ok: true });
    assert!(numbers(&late).is_empty(), "a late outcome numbers nothing: {late:?}");
    let ignored = logs(&late);
    assert_eq!(ignored.len(), 1, "the late outcome is logged once: {ignored:?}");
    assert!(
        ignored[0].contains("no running reset"),
        "the line says the ticket names no running reset: {ignored:?}"
    );
    assert_eq!(requests_done(&driver, model), 3, "the count is still kept: {late:?}");
    let records = records_of(&driver, model);
    assert_eq!(
        records.iter().find(|record| record.turn == mid).and_then(|r| r.number),
        Some(3),
        "the held settle keeps its number: {records:?}"
    );
}

/// Python: adapted - the generation a settle is accounted on is the engine's
/// generation NOW (`basalt @ 0db0a4faa serve/service.py` 1265-1270:
/// `_drop_stale_best` reads `getattr(self.engine, "gen", ...)` at the moment it
/// looks), not the one the request was served on.
///
/// The property: a turn granted on generation G1 leaves, the replica moves to
/// the newer G2, and the stale report that stores its summary carries G2.
#[test]
fn a_stale_lease_summary_carries_the_replicas_generation_now() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, served) = resident(&mut driver);

    let turn = grant(&mut driver, model, replica, served);
    driver.step(Event::Leave(turn));
    let newer = driver.core_mut().next_generation();
    move_replica_to(&mut driver, replica, newer);

    let effects = driver.step(Event::RequestEnded {
        turn,
        replica,
        generation: served,
        summary: Some(Box::new(reported())),
    });

    assert_eq!(
        generations(&effects),
        vec![Some(newer)],
        "the accounted generation is the replica's now, not the served {served:?}"
    );
    let records = records_of(&driver, model);
    assert_eq!(
        records.iter().find(|record| record.turn == turn).and_then(|r| r.number),
        Some(1),
        "the stale report still numbers its row: {records:?}"
    );
}

/// Python: adapted - `/api/totals-reset` on a model that is not shown answers
/// the route's wait whatever happens to the books
/// (`basalt @ 0db0a4faa serve/handler.py` 731-744).
///
/// The property: a reset for a model the core does not hold still emits
/// `Effect::TotalsReset` with the empty name, and leaves no reset state at all.
#[test]
fn a_totals_reset_for_an_unknown_model_still_emits_its_ticket_and_leaves_no_state() {
    let mut driver = Driver::new(Config::default());
    let unknown = ModelId(9_999);

    let effects = driver.step(Event::TotalsReset {
        model: unknown,
        ticket: 13,
    });

    assert_eq!(
        resets(&effects),
        vec![(String::new(), 13u64)],
        "the unknown model's reset is answered with its ticket and an empty name"
    );
    assert!(
        driver.core().totals_resets.is_empty(),
        "an unknown model's reset leaves no state: {:?}",
        driver.core().totals_resets
    );
}

/// Python: adapted - the history is a capped deque (`basalt @ 0db0a4faa
/// serve/service.py` 250: `deque(maxlen=500)`), so a row the cap dropped is
/// dropped from the history, but the accounting block (2303-2309) numbers and
/// books EVERY settled request: `requests_done` and the totals do not skip a
/// row the history no longer holds.
///
/// The property: 600 requests settle during ONE pending reset, then `ok: true` -
/// all 600 are accounted, numbers 1..600 in settle order, `requests_done` is
/// 600, and the history holds the newest 500 of them numbered 101..600.
#[test]
fn every_settle_of_one_pending_reset_is_accounted_even_whose_record_the_cap_evicted() {
    const SETTLES: usize = 600;

    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    driver.step(Event::TotalsReset { model, ticket: 1 });
    for _ in 0..SETTLES {
        settle(&mut driver, model, replica, generation);
    }
    assert_eq!(
        requests_done(&driver, model),
        0,
        "nothing is numbered while the reset runs"
    );

    let outcome = driver.step(Event::TotalsResetDone { ticket: 1, ok: true });

    let accounted = numbers(&outcome);
    assert_eq!(
        accounted.len(),
        SETTLES,
        "every settle emitted one RequestAccounted: {}",
        accounted.len()
    );
    assert_eq!(
        accounted.first().copied(),
        Some(1),
        "the first is number 1: {:?}",
        accounted.first()
    );
    assert_eq!(
        accounted.last().copied(),
        Some(SETTLES as u64),
        "the last is number {SETTLES}: {:?}",
        accounted.last()
    );
    assert!(
        ascending_by_one(&accounted, 1),
        "the numbers are 1..{SETTLES} in settle order"
    );
    assert_eq!(
        requests_done(&driver, model),
        SETTLES as u64,
        "requests_done equals the number of settles"
    );

    let records = records_of(&driver, model);
    assert_eq!(
        records.len(),
        HISTORY_LIMIT,
        "the history holds the newest {HISTORY_LIMIT}: {}",
        records.len()
    );
    let kept: Vec<u64> = records.iter().filter_map(|record| record.number).collect();
    assert_eq!(kept.len(), HISTORY_LIMIT, "every kept row is numbered: {}", kept.len());
    assert!(
        ascending_by_one(&kept, SETTLES as u64 - HISTORY_LIMIT as u64 + 1),
        "the kept rows are the newest {HISTORY_LIMIT}, numbered {}..{SETTLES}",
        SETTLES as u64 - HISTORY_LIMIT as u64 + 1
    );
    assert!(
        !records.iter().any(|record| record.summary.is_none()),
        "no kept row is left unsummarised"
    );
}

/// Python: adapted - the router's own bound on a reset that never answers rides
/// the core's `Tick`, and `next_deadline` is the actor's promise of the next one
/// (`docs/design.md` §4.1). `on_totals_reset` folds the reset's deadline into
/// that promise ONCE, as the earlier of two: when an earlier deadline fires
/// first - a queued request's queue beat - the fold keeps the earlier, and once
/// that `Tick` has run and the queue has drained nothing re-arms the reset's
/// bound, so the reset would stay pending for good. The sweep is what keeps it
/// armed: every `Tick` folds the earliest pending reset's deadline back in.
///
/// The property: a reset begun while an earlier deadline (a queued request's
/// beat) stands survives that deadline's `Tick` and the queue's drain; advancing
/// to the next deadline repeatedly ends the reset as failed exactly at
/// `TOTALS_RESET_DEADLINE` - one line names the ticket, the count is kept.
#[test]
fn the_sweep_rearms_a_pending_reset_when_an_earlier_deadline_fires_first() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    // One accounted request, so the sweep's "count kept" has a count to keep.
    settle(&mut driver, model, replica, generation);
    assert_eq!(requests_done(&driver, model), 1, "one accounted");
    // A request still running: the pass decides nothing for the queued model
    // while one runs, so no swap opens under it.
    grant(&mut driver, model, replica, generation);

    // A second model with no engine: its request queues, and the queue's beat
    // arms the earlier deadline.
    let other = driver.core_mut().next_model();
    driver
        .core_mut()
        .models
        .insert(other, Model::new("other".to_string(), vec![], vec![]));
    let queued = driver.join(other);
    let Some(earlier) = driver.core().next_deadline else {
        panic!("the queue's beat arms a deadline");
    };
    assert!(
        earlier < driver.now() + TOTALS_RESET_DEADLINE,
        "the beat's deadline is earlier than the reset's would be"
    );

    // The reset begins while that earlier deadline stands: the fold keeps the
    // earlier one, so the reset's own bound is not armed yet.
    let began = driver.now();
    let reset = driver.step(Event::TotalsReset { model, ticket: 7 });
    assert_eq!(resets(&reset), vec![("acct".to_string(), 7u64)], "the reset goes out");
    assert_eq!(
        driver.core().next_deadline,
        Some(earlier),
        "the fold keeps the earlier deadline"
    );

    // The earlier `Tick` happens: the reset is not due, so it stands pending.
    let at_earlier = driver.advance_to_next_deadline();
    assert!(
        !driver.core().totals_resets.is_empty(),
        "the reset is not due at the earlier deadline: {at_earlier:?}"
    );
    // ...and the queue drains.
    driver.step(Event::Unsubmitted(queued));
    assert!(driver.core().queue.is_empty(), "the queue drained");

    // Advancing to the next deadline repeatedly: the reset must end as failed
    // at TOTALS_RESET_DEADLINE.
    let mut swept = Vec::new();
    for _ in 0..4 {
        if driver.core().totals_resets.is_empty() {
            break;
        }
        swept.extend(driver.advance_to_next_deadline());
    }
    assert!(
        driver.core().totals_resets.is_empty(),
        "the reset ended as failed: {:?}",
        driver.core().totals_resets
    );
    let named = logs(&swept);
    assert_eq!(named.len(), 1, "one line names the ticket: {named:?}");
    assert!(named[0].contains('7'), "the line names ticket 7: {named:?}");
    assert_eq!(
        driver.now(),
        began + TOTALS_RESET_DEADLINE,
        "the reset ended at its own deadline"
    );
    assert_eq!(requests_done(&driver, model), 1, "the count is kept: {swept:?}");
}

/// Python: adapted - one row per finished request: `serve/service.py` 2325
/// writes the row in the request's own `finally`, which runs once per request.
/// A duplicate report for a turn whose record the history cap already evicted
/// must not number the turn twice: the turn's `HeldSettle` stands once, however
/// often the turn is reported while the reset runs.
///
/// The property: `HISTORY_LIMIT` + 1 settles during one pending reset (the cap
/// evicts the first turn's record), then a second report for that first turn,
/// then `ok: true` - exactly one `RequestAccounted` per turn: 501 accounted,
/// numbers 1..501 in settle order, `requests_done` 501.
#[test]
fn a_turn_reported_twice_during_one_pending_reset_is_numbered_once() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    driver.step(Event::TotalsReset { model, ticket: 1 });

    // HISTORY_LIMIT + 1 settles: the cap evicts the first turn's record from
    // the history while its settle stands held.
    let (first, _) = settle(&mut driver, model, replica, generation);
    for _ in 0..HISTORY_LIMIT {
        settle(&mut driver, model, replica, generation);
    }
    assert!(
        !records_of(&driver, model).iter().any(|record| record.turn == first),
        "the cap evicted the first turn's record"
    );

    // A second report for the evicted turn: its lease is stale (the turn left
    // at its first end), so the report stores nothing it numbers now - and it
    // must not add the turn to the held settles a second time.
    let second = driver.step(Event::RequestEnded {
        turn: first,
        replica,
        generation,
        summary: Some(Box::new(reported())),
    });
    assert!(
        numbers(&second).is_empty(),
        "the second report numbers nothing while the reset runs: {second:?}"
    );

    let outcome = driver.step(Event::TotalsResetDone { ticket: 1, ok: true });
    let accounted = numbers(&outcome);
    assert_eq!(
        accounted.len(),
        HISTORY_LIMIT + 1,
        "one RequestAccounted per turn: {}",
        accounted.len()
    );
    assert!(
        ascending_by_one(&accounted, 1),
        "the numbers are 1..={} in settle order",
        HISTORY_LIMIT + 1
    );
    assert_eq!(
        requests_done(&driver, model),
        HISTORY_LIMIT as u64 + 1,
        "the count is one per turn, not two for the reported-twice turn"
    );
}

/// Python: one row per finished request, written in the request's own `finally`
/// (`basalt @ 0db0a4faa serve/service.py` 2325), into a capped deque
/// (`deque(maxlen=500)`, 250): the newest 500 rows stand, the evicted ones are
/// gone for good. A duplicate report for a turn whose record the cap already
/// evicted must not push a second row: the turn's `HeldSettle` already carries
/// its summary, and the row the outcome numbers is the one row Python writes.
///
/// The property: `HISTORY_LIMIT` + 1 settles during one pending reset (the cap
/// evicts the first turn's record), a duplicate report for that evicted turn,
/// then `ok: true` - the history holds exactly the newest `HISTORY_LIMIT` rows,
/// numbered ascending from 2, and no row stands for the evicted turn.
#[test]
fn a_duplicate_report_for_an_evicted_turn_pushes_no_history_row() {
    let mut driver = Driver::new(Config::default());
    let (model, replica, generation) = resident(&mut driver);

    driver.step(Event::TotalsReset { model, ticket: 1 });

    // HISTORY_LIMIT + 1 settles: the cap evicts the first turn's record from
    // the history while its settle stands held.
    let (first, _) = settle(&mut driver, model, replica, generation);
    for _ in 0..HISTORY_LIMIT {
        settle(&mut driver, model, replica, generation);
    }
    assert!(
        !records_of(&driver, model).iter().any(|record| record.turn == first),
        "the cap evicted the first turn's record"
    );

    // A duplicate report for the evicted turn: the turn is already held, so the
    // report stores no row of its own - the held settle carries it.
    let second = driver.step(Event::RequestEnded {
        turn: first,
        replica,
        generation,
        summary: Some(Box::new(reported())),
    });
    assert!(
        numbers(&second).is_empty(),
        "the second report numbers nothing while the reset runs: {second:?}"
    );
    assert!(
        !records_of(&driver, model).iter().any(|record| record.turn == first),
        "the duplicate report pushed no row for the held turn"
    );

    let outcome = driver.step(Event::TotalsResetDone { ticket: 1, ok: true });
    let accounted = numbers(&outcome);
    assert_eq!(
        accounted.len(),
        HISTORY_LIMIT + 1,
        "one RequestAccounted per turn: {}",
        accounted.len()
    );
    assert!(
        ascending_by_one(&accounted, 1),
        "the numbers are 1..={} in settle order",
        HISTORY_LIMIT + 1
    );
    assert_eq!(
        requests_done(&driver, model),
        HISTORY_LIMIT as u64 + 1,
        "the count is one per turn"
    );

    let records = records_of(&driver, model);
    assert_eq!(
        records.len(),
        HISTORY_LIMIT,
        "the history holds the newest {HISTORY_LIMIT}: {}",
        records.len()
    );
    assert!(
        !records.iter().any(|record| record.turn == first),
        "no row stands for the evicted turn"
    );
    let kept: Vec<u64> = records.iter().filter_map(|record| record.number).collect();
    assert_eq!(kept.len(), HISTORY_LIMIT, "every kept row is numbered: {}", kept.len());
    assert!(
        ascending_by_one(&kept, 2),
        "the kept rows are the newest {HISTORY_LIMIT}, numbered 2..={}",
        HISTORY_LIMIT + 1
    );
}

/// Python: adapted - the lock serializes the resets (`basalt @ 0db0a4faa
/// serve/handler.py` 737: `with shown.status_lock`); a queued reset starts when
/// the one before it ends. The Core arms its sweep deadline when a reset
/// STARTS, and an old deadline that has already passed must not be kept
/// (TM10b-2a H1's second site: `end_totals_reset` starting the queued reset).
///
/// The property: reset t1 runs, reset t2 queues, the clock stands past a stale
/// armed deadline; `done(t1, ok)` starts t2 and `next_deadline` is exactly
/// `TOTALS_RESET_DEADLINE` ahead of now, not the stale instant.
#[test]
fn a_queued_reset_that_starts_replaces_a_passed_deadline() {
    let mut driver = Driver::new(Config::default());
    let (model, _replica, _generation) = resident(&mut driver);
    driver.step(Event::TotalsReset { model, ticket: 11 });
    driver.step(Event::TotalsReset { model, ticket: 22 });
    driver.advance(std::time::Duration::from_secs(10));
    let Some(stale) = driver.now().checked_sub(std::time::Duration::from_secs(5)) else {
        panic!("the clock stands more than five seconds after its base");
    };
    driver.core_mut().next_deadline = Some(stale);

    driver.step(Event::TotalsResetDone { ticket: 11, ok: true });

    assert_eq!(
        driver.core().totals_resets.get(&model).map(|state| state.running.0),
        Some(22),
        "t2 runs now"
    );
    assert_eq!(
        driver.core().next_deadline,
        Some(driver.now() + TOTALS_RESET_DEADLINE),
        "the queued reset's sweep is armed ahead, the stale instant replaced"
    );
}

/// The no-spin claim for a pending reset: the actor keeps a passed deadline
/// while a reset is pending, so the sweep's `Tick` must leave `next_deadline`
/// ahead of now or nothing owed.
///
/// Python: adapted - Python has no timeout on the reset (`serve/handler.py`
/// 737-742); the bound is the Core's own (`TOTALS_RESET_DEADLINE`).
///
/// The property: a reset pending on an idle router, the clock run from Tick to
/// Tick, with another owner's deadline falling due first: each Tick moves the
/// clock, the reset ends as failed at its bound, and the Ticks stay few.
#[test]
fn a_pending_reset_never_leaves_a_passed_deadline_after_a_tick() {
    let mut driver = Driver::new(Config::default());
    let (model, _replica, _generation) = resident(&mut driver);
    driver.step(Event::TotalsReset { model, ticket: 11 });
    let started = driver.now();
    // Another owner's deadline (a hold's read, a park retry) is armed earlier
    // than the reset's bound and falls due first: that Tick is the one on
    // which the sweep must re-arm the still-pending reset ahead.
    driver.core_mut().next_deadline = Some(started + std::time::Duration::from_secs(1));
    let mut ticks = 0usize;
    while driver.core().totals_resets.contains_key(&model) {
        ticks += 1;
        assert!(
            ticks <= 10,
            "the reset never ended after {ticks} Ticks: a spin or a stall"
        );
        let before = driver.now();
        driver.advance_to_next_deadline();
        assert!(driver.now() > before, "Tick {ticks} did not move the clock");
        if driver.core().totals_resets.contains_key(&model) {
            let now = driver.now();
            match driver.core().next_deadline {
                Some(at) if at > now => {}
                other => panic!("a pending reset needs its next Tick ahead, got {other:?} at {now:?}"),
            }
        }
    }
    assert!(
        driver.now() - started >= TOTALS_RESET_DEADLINE,
        "the reset ended as failed at its bound, not before it"
    );
}

/// Python: adapted - the lock serializes the resets (`basalt @ 0db0a4faa
/// serve/handler.py` 737: `with shown.status_lock`); the bound is the Core's
/// own (`TOTALS_RESET_DEADLINE`), Python has none. The Driver has no park
/// rule, so this is the test that pins the fold's own output: the actor keeps
/// a passed deadline while a reset is pending, but the Core's state must not
/// hold a stale instant after a reset's start.
///
/// The property: the Core holds a stale passed deadline when the FIRST reset
/// starts; the reset runs, and `next_deadline` is exactly
/// `TOTALS_RESET_DEADLINE` ahead of now, not the stale instant.
#[test]
fn a_reset_that_starts_replaces_a_passed_deadline() {
    let mut driver = Driver::new(Config::default());
    let (model, _replica, _generation) = resident(&mut driver);
    driver.advance(std::time::Duration::from_secs(10));
    let Some(stale) = driver.now().checked_sub(std::time::Duration::from_secs(5)) else {
        panic!("the clock stands more than five seconds after its base");
    };
    driver.core_mut().next_deadline = Some(stale);

    driver.step(Event::TotalsReset { model, ticket: 11 });

    assert_eq!(
        driver.core().totals_resets.get(&model).map(|state| state.running.0),
        Some(11),
        "the reset runs"
    );
    assert_eq!(
        driver.core().next_deadline,
        Some(driver.now() + TOTALS_RESET_DEADLINE),
        "the reset's sweep is armed ahead, the stale instant replaced"
    );
}
