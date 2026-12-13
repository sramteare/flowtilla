//! TM10b-2a fix run G-router (lane A), H1: a totals reset begun on an IDLE
//! router is still swept. The actor parks on a `next_deadline` that lies in the
//! past when the queue is empty and no op is overdue, so the reset's bound has
//! to REPLACE a passed deadline at the start (`schedule::on_totals_reset`), not
//! fold behind it: after a request the field holds the last queue beat, soon in
//! the past, and a plain min keeps it - no `Tick` is armed, the sweep never
//! runs, and with a wedged owner the model's numbering freezes for good.
//!
//! Python: the reset's outcome is the file owner's answer (`basalt @
//! 0db0a4faa serve/handler.py` 737-742); a wedged owner never answers it, and
//! the core's own bound ends the reset as failed on the `Tick`, keeping the
//! shape of Python's books: the held settle is numbered and accounted from the
//! kept count (`serve/service.py` 2303-2309) - here number 2, after the one
//! request accounted before the reset.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_hw::hardware::{CardReading, Snapshot};
use flowtilla_router::actor::{AccountingHook, Hooks, KillHook, PersistHook, Router, RouterHandle};
use flowtilla_router::api::RequestSummary;
use flowtilla_router::bounds::{HOLDER_BEAT, TOTALS_RESET_DEADLINE};
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{Generation, ModelId, RamNeeds, ReplicaId, ReplicaState, Reply, TurnId};
use std::collections::BTreeSet;

mod common;

use common::{cold_replica, drive, registered_model, settle};

/// The accounting seam's recording stand-in (the wedged owner): it records
/// every `accounted` and `totals_reset` call and NEVER reports an outcome, so
/// a pending reset can only end on the core's own bound.
#[derive(Default)]
struct RecordingAccounting {
    accounted: AtomicU64,
    last_number: AtomicU64,
    resets: AtomicU64,
}

impl RecordingAccounting {
    /// The recorded calls: how many requests were accounted, the last number
    /// they carried, and how many resets the hook saw.
    fn counts(&self) -> (u64, u64, u64) {
        (
            self.accounted.load(Ordering::SeqCst),
            self.last_number.load(Ordering::SeqCst),
            self.resets.load(Ordering::SeqCst),
        )
    }
}

impl AccountingHook for RecordingAccounting {
    fn accounted(&self, _model: &str, number: u64, _generation: Option<Generation>, _summary: &RequestSummary) {
        self.accounted.fetch_add(1, Ordering::SeqCst);
        self.last_number.store(number, Ordering::SeqCst);
    }

    fn totals_reset(&self, _model: &str, _ticket: u64) {
        self.resets.fetch_add(1, Ordering::SeqCst);
    }
}

/// A kill hook that never kills: the test starts no engine.
struct SilentKill;

impl KillHook for SilentKill {
    fn kill(&self, _pid: u32) {}
}

/// A persist hook that writes nothing: the test persists no ledger.
struct SilentPersist;

impl PersistHook for SilentPersist {
    fn persist(&self, _needs: &RamNeeds) -> Result<(), String> {
        Ok(())
    }
}

/// The summary a finished request reports (the pattern of
/// `accounting_tm10b2a_reset.rs`'s `reported`).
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

/// A core with one model resident and current, with a running engine (the
/// pattern of `actor.rs`'s `loaded_model`), and the generation its engine
/// stands at.
fn loaded(core: &mut Core, name: &str) -> (ModelId, ReplicaId, Generation) {
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    registered_model(core, name, model, vec![replica], Vec::new());
    let generation = core.next_generation();
    match core.replicas.get_mut(&replica) {
        Some(entry) => {
            entry.state = ReplicaState::Resident {
                placement: None,
                generation,
                pid: Some(4242),
                draining: None,
                drain_deadline: None,
            };
        }
        None => panic!("the replica stands"),
    }
    core.residents.push(model);
    core.current = Some(model);
    (model, replica, generation)
}

/// The router actor with the recording accounting hook and no machine seams.
fn spawn(core: Core, accounting: Arc<RecordingAccounting>) -> RouterHandle {
    Router::spawn(
        core,
        BTreeMap::new(),
        None,
        Hooks {
            kill: Arc::new(SilentKill),
            persist: Arc::new(SilentPersist),
            accounting,
        },
    )
}

/// One request joined and granted: its turn and the replica it runs on.
async fn granted_turn(handle: &RouterHandle, model: ModelId) -> (TurnId, ReplicaId) {
    let turn = handle.ids().next_turn();
    let waiter = match handle.join(turn, model, true, false, None, String::new()) {
        Ok(waiter) => waiter,
        Err(err) => panic!("the join was refused: {err:?}"),
    };
    let reply = match settle(waiter).await {
        Ok(reply) => reply,
        Err(err) => panic!("the answer never travelled: {err:?}"),
    };
    let Reply::Granted { turn, replica } = reply else {
        panic!("the loaded model grants at once: {reply:?}");
    };
    (turn, replica)
}

/// One request reported ended with its summary.
fn end_request(handle: &RouterHandle, turn: TurnId, replica: ReplicaId, generation: Generation) {
    match handle.request_ended(turn, replica, generation, Some(reported())) {
        Ok(()) => {}
        Err(err) => panic!("the report was refused: {err:?}"),
    }
}

/// The property (H1): a reset begun while the router is idle - its
/// `next_deadline` a past queue beat the actor's park rule has dropped - is
/// still swept at `TOTALS_RESET_DEADLINE`: a `Tick` comes, the reset ends as
/// failed (the count is kept), and the held settle is accounted with the kept
/// number. With the plain min fold at the start the past beat is kept, no
/// `Tick` is armed, the actor parks, and the accounted call never comes - the
/// bounded wait below fails instead of hanging.
#[tokio::test(start_paused = true)]
async fn a_reset_begun_on_an_idle_router_is_still_swept() {
    let mut core = Core::new(Config::default());
    let (model, _replica, generation) = loaded(&mut core, "Acct");
    // A second model with no engine: a turn of it can never be granted, so it
    // stands in the queue and the queue's beat arms the earlier deadline - the
    // past `next_deadline` a reset begun later must not fold behind.
    let empty = core.next_model();
    registered_model(&mut core, "Empty", empty, Vec::new(), Vec::new());
    let hook = Arc::new(RecordingAccounting::default());
    let handle = spawn(core, hook.clone());

    // One request runs to its end: accounted as number 1.
    let (turn, replica) = granted_turn(&handle, model).await;
    end_request(&handle, turn, replica, generation);
    drive().await;
    let (count, last, _) = hook.counts();
    assert_eq!((count, last), (1, 1), "the first request is accounted as number 1");

    // A second turn runs and stands: while one runs the pass decides nothing for
    // another head, so the queued turn below keeps its place undisturbed. The
    // never-grantable turn queues, the beat arms at `HOLDER_BEAT`, and the turn
    // leaves again (unsubmitted): the queue drains, the beat stands.
    let (_running, _running_replica) = granted_turn(&handle, model).await;
    let stuck = handle.ids().next_turn();
    let _stuck_waiter = match handle.join(stuck, empty, true, false, None, String::new()) {
        Ok(waiter) => waiter,
        Err(err) => panic!("the join was refused: {err:?}"),
    };
    drive().await;
    match handle.unsubmitted(stuck) {
        Ok(()) => {}
        Err(err) => panic!("the unsubmitted was refused: {err:?}"),
    }
    drive().await;

    // Past the beat: the router is idle, the deadline lies in the past, and the
    // actor parks on it.
    tokio::time::advance(Duration::from_millis(60)).await;
    drive().await;

    // The reset begins on the idle router; the wedged owner never answers it.
    match handle.totals_reset(model, 1) {
        Ok(()) => {}
        Err(err) => panic!("the reset was refused: {err:?}"),
    }
    drive().await;
    let (_, _, resets) = hook.counts();
    assert_eq!(resets, 1, "the hook saw the reset");

    // One more request runs to its end while the reset is pending: held.
    let (held_turn, held_replica) = granted_turn(&handle, model).await;
    end_request(&handle, held_turn, held_replica, generation);
    drive().await;

    // Past the reset's bound: a `Tick` must come and the sweep must end the
    // reset as failed - the held request accounted with the kept number (2),
    // within the deadline plus one beat.
    tokio::time::advance(TOTALS_RESET_DEADLINE).await;
    drive().await;
    let swept = tokio::time::timeout(HOLDER_BEAT, async {
        loop {
            let (count, last, _) = hook.counts();
            if count == 2 && last == 2 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    assert!(
        swept.is_ok(),
        "the held request was never accounted within the deadline plus one beat: \
         the sweep's Tick never came (the reset's bound folded behind a past deadline)"
    );
    let (count, last, _) = hook.counts();
    assert_eq!((count, last), (2, 2), "the held request is accounted as number 2");
}

/// One machine reading: card 0 with `free` MiB free.
fn reading(free: u64) -> Snapshot {
    Snapshot {
        taken_at: std::time::Instant::now(),
        cards: vec![CardReading {
            nvml_index: 0,
            cuda_index: Some(0),
            total_mib: Some(40 * 1024),
            free_mib: Some(free),
            processes: Some(Vec::new()),
        }],
        available_ram_mib: Some(64 * 1024),
    }
}

/// Send one reading to the actor.
fn send_reading(handle: &RouterHandle, free: u64) {
    match handle.hw(reading(free)) {
        Ok(()) => {}
        Err(err) => panic!("the reading was refused: {err}"),
    }
}

/// TM10b-2a round 4, review MEDIUM (the biased select): the actor's `select!`
/// polls the inbox BEFORE a timer that has elapsed, so an event already waiting
/// when the timer fires is handled at a `now` past the deadline. On an empty
/// queue that event's own pass re-arms nothing, and the park rule used to drop
/// the passed deadline: a VRAM wait whose turn had left then had no poll and no
/// 15 s bound for good.
///
/// Python: adapted - `serve/service.py` 485-496 polls the free VRAM every half
/// second inside a 15 s bound in a thread that cannot lose its wake-up, and
/// raises `GpuBusy` past it; the wait runs out its bound even if the client
/// went away.
///
/// The property: a model waits for free VRAM, its only queued turn is
/// unsubmitted, a machine reading is already waiting in the inbox when the poll
/// falls due, and the wait still ends at its 15 s bound (the core drops it).
#[tokio::test(start_paused = true)]
async fn a_vram_wait_whose_poll_falls_due_behind_an_event_still_ends_at_its_bound() {
    let mut core = Core::new(Config {
        min_free_vram_mib: 8000,
        ..Config::default()
    });
    let model = core.next_model();
    let replica = cold_replica(&mut core, model, Some(BTreeSet::from([0u32])));
    registered_model(&mut core, "Waits", model, vec![replica], Vec::new());
    let hook = Arc::new(RecordingAccounting::default());
    let handle = spawn(core, hook);
    send_reading(&handle, 2000);
    drive().await;

    // The load waits for the VRAM; the client goes.
    let turn = handle.ids().next_turn();
    let _waiter = match handle.join(turn, model, true, false, None, String::new()) {
        Ok(waiter) => waiter,
        Err(err) => panic!("the join was refused: {err:?}"),
    };
    drive().await;
    match handle.unsubmitted(turn) {
        Ok(()) => {}
        Err(err) => panic!("the unsubmitted was refused: {err:?}"),
    }
    drive().await;

    // The poll falls due (500 ms after the wait began) with a reading already
    // in the inbox: the actor handles the reading first, at a `now` past the
    // poll's deadline.
    send_reading(&handle, 2000);
    tokio::time::advance(Duration::from_millis(600)).await;
    drive().await;

    // The wait's bound is 15 s from its start: a Tick must still come and
    // end it.
    tokio::time::advance(Duration::from_secs(16)).await;
    drive().await;
    let core = match handle.stop().await {
        Ok(core) => core,
        Err(err) => panic!("the actor stops and hands the core back: {err}"),
    };
    assert!(
        core.vram_wait.is_empty(),
        "the wait ran out its 15 s bound: a Tick came after the reading behind which the poll fell due"
    );
}

/// The same hole for a pending totals reset: the reset's bound is a deadline
/// armed once, an event waiting in the inbox when it falls due is handled
/// first, and the park rule must keep the passed deadline while a reset is
/// pending so its sweep still runs.
///
/// Python: adapted, as `a_reset_begun_on_an_idle_router_is_still_swept`.
///
/// The property: a reset pending on an idle router, a machine reading already
/// waiting in the inbox when the bound falls due; the held request is still
/// accounted with the kept number (2).
#[tokio::test(start_paused = true)]
async fn a_reset_whose_bound_falls_due_behind_an_event_is_still_swept() {
    let mut core = Core::new(Config::default());
    let (model, _replica, generation) = loaded(&mut core, "Acct");
    let hook = Arc::new(RecordingAccounting::default());
    let handle = spawn(core, hook.clone());

    let (turn, replica) = granted_turn(&handle, model).await;
    end_request(&handle, turn, replica, generation);
    drive().await;
    match handle.totals_reset(model, 1) {
        Ok(()) => {}
        Err(err) => panic!("the reset was refused: {err:?}"),
    }
    drive().await;
    let (held_turn, held_replica) = granted_turn(&handle, model).await;
    end_request(&handle, held_turn, held_replica, generation);
    drive().await;
    let (count, _, _) = hook.counts();
    assert_eq!(count, 1, "the second request is held behind the pending reset");

    // The bound falls due with a reading already waiting in the inbox.
    send_reading(&handle, 20_000);
    tokio::time::advance(TOTALS_RESET_DEADLINE + Duration::from_millis(10)).await;
    drive().await;
    let swept = tokio::time::timeout(HOLDER_BEAT, async {
        loop {
            let (count, last, _) = hook.counts();
            if count == 2 && last == 2 {
                return;
            }
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await;
    assert!(
        swept.is_ok(),
        "the held request was never accounted: the sweep's Tick never came after the event behind which the bound fell due"
    );
}
