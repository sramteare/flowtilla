//! SWAPLOG r1: the two lines the router actor writes for every engine op it
//! runs - `swap start` at `spawn_op` and `swap end` when the op's
//! `Event::OpDone` comes back - and nothing else: the swap logic is untouched,
//! the lines are the actor's own.
//!
//! ## What is driven here
//!
//! The actor is driven the way the other actor tests drive it (`actor.rs`,
//! `vram_reserve.rs`): a `Core` built by hand, `Router::spawn` over
//! `flowtilla_engine`'s `FakeBackend`, tokio's paused clock
//! (`start_paused`), and the `tracing_subscriber::fmt` capture of
//! `flowtilla-server`'s `metrics_tm10_live.rs` reading the lines back.
//!
//! The end paths one test per end path covers (the path list is in
//! `logs/swaplog-report.md`): the normal end (a successful load, with the
//! paused-clock duration a held start measures), the engine's error (a start
//! the engine fails), the overrun (a start held past the op's deadline), the
//! no-backend early report (an op the actor starts with no backend wired), the
//! lost end (SWAPLOG r4: an effect task that dies without reporting its op -
//! the task's own id names the op, so the start ends with the `lost:` error
//! keyed on the task's death and no `OpDone` is ever seen), and the r3 review's
//! race (SWAPLOG r4: an op the core's deadline sweep took out of its table while
//! its task was still running - the task's later `OpDone` is the real end, never
//! a `lost:` one).
//! The swap test carries a swap's target on the ending model's lines and `-`
//! on the loading model's, and the sleep/wake test pins the `sleep` and `wake`
//! kind words - the fake backend supports both (`can_sleep`).
//!
//! Every test also counts: one start line per end line, in order. SWAPLOG r2:
//! the lines are captured as JSON (`tracing_subscriber::fmt().json()`) and every
//! test also asserts the events' named fields - `event`, `op` (pairing each end
//! with its start), `kind`, `model`, `replica`, `cards`, `for_model`, and on the
//! end `duration_s` (exact on the paused clock), `result` and `error`.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::manual_async_fn,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;
use std::future::Future;
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::Gate;
use flowtilla_engine::outcome::{EngineError, EngineResult};

use flowtilla_router::actor::{Hooks, ReplicaBackend, Router};
use flowtilla_router::bounds;
use flowtilla_router::core::state::{Config, Core, Model, Placement};
use flowtilla_router::core::types::{Cards, ModelId, ReplicaId, ReplicaState, Reply};
use serde_json::{json, Value};

mod common;

use common::{cards, cold_replica, drive, registered_model, settle};

// ---------------------------------------------------------------------------
// The capture: the actor's lines through a `tracing_subscriber::fmt` writer
// into a buffer (the pattern `flowtilla-server`'s `metrics_tm10_live.rs`
// sets: a `SyncSender` the test reads back).
// ---------------------------------------------------------------------------

/// A `tracing_subscriber::fmt` writer that forwards every slice over a sync
/// channel, so a test reads the captured lines back. The capacity is one no
/// test fills, so `try_send` always lands.
#[derive(Clone)]
struct Capture(std::sync::mpsc::SyncSender<Vec<u8>>);

impl std::io::Write for Capture {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0
            .try_send(buf.to_vec())
            .map_err(|_| std::io::Error::other("the capture channel is full or closed"))?;
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl tracing_subscriber::fmt::MakeWriter<'_> for Capture {
    type Writer = Capture;

    fn make_writer(&self) -> Capture {
        self.clone()
    }
}

/// The capture subscriber installed as this thread's default, and the channel
/// that reads the lines back: every line the actor logs rides it (the actor
/// runs on this thread's runtime, the way `metrics_tm10_live.rs` captures).
/// The guard must outlive the test: the actor logs until it stops.
fn capture() -> (tracing::subscriber::DefaultGuard, std::sync::mpsc::Receiver<Vec<u8>>) {
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4096);
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_ansi(false)
        .with_writer(Capture(tx))
        .finish();
    let guard = tracing::subscriber::set_default(subscriber);
    (guard, rx)
}

/// Everything captured so far, as text.
fn captured_text(rx: &std::sync::mpsc::Receiver<Vec<u8>>) -> String {
    let mut text = String::new();
    while let Ok(buf) = rx.try_recv() {
        text.push_str(&String::from_utf8_lossy(&buf));
    }
    text
}

/// The swap log events captured so far, in order, each parsed as JSON. Only
/// the `flowtilla::swap` target's events are kept: the actor's other lines
/// (the debug and error lines) carry their own target and are not swap events
/// (SWAPLOG r2: the events are captured as JSON lines).
fn swap_events(text: &str) -> Vec<Value> {
    text.lines()
        .filter_map(|line| serde_json::from_str::<Value>(line).ok())
        .filter(|event| event.get("target").and_then(|target| target.as_str()) == Some("flowtilla::swap"))
        .collect()
}

/// The swap log lines captured so far, in order, each as its message: the
/// `swap start:`/`swap end:` readable text the JSON event's `fields.message`
/// carries (SWAPLOG r2: the readable text is unchanged from r1).
fn swap_messages(text: &str) -> Vec<String> {
    swap_events(text)
        .iter()
        .map(|event| {
            event["fields"]["message"]
                .as_str()
                .expect("a swap event carries its message")
                .to_string()
        })
        .collect()
}

/// The starts and the ends of `messages`, counted: every start has exactly
/// one end (SWAPLOG r1's rule, counted in every test).
fn assert_paired(messages: &[String]) {
    let starts = messages.iter().filter(|line| line.starts_with("swap start:")).count();
    let ends = messages.iter().filter(|line| line.starts_with("swap end:")).count();
    assert_eq!(starts, ends, "every start line has exactly one end line: {messages:?}");
}

/// Asserts one captured swap event carries each expected field with the
/// expected value (SWAPLOG r2: "assert every field value"). Every `(key,
/// value)` pair must be present in the event's `fields` object and equal to
/// `value`; a missing or renamed field fails, because its `get` is `None`.
fn assert_fields(event: &Value, expected: &[(&str, Value)]) {
    let fields = event.get("fields").expect("the swap event carries a fields object");
    for (key, value) in expected {
        assert_eq!(
            fields.get(*key),
            Some(value),
            "the field `{key}` of the event {event} is not {value:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// The fixtures: the actor.rs set-up (a hand-built core, one backend per
// replica, the paused clock) with the two model shapes the swap log reads.
// ---------------------------------------------------------------------------

/// A core with one model registered and cold, its engine on `cards` (T12, P1).
fn cold_model(core: &mut Core, name: &str, cards: Cards) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = cold_replica(core, model, cards);
    registered_model(core, name, model, vec![replica], Vec::new());
    (model, replica)
}

/// A core with a model resident on a written placement (R1.7, T12): the state
/// a finished load leaves behind, with the model's `active` on the placement
/// whose cards the swap log lists first. Returns the model and its engine.
fn resident_on_placement(core: &mut Core, name: &str, placement_cards: Cards) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: placement_cards,
            gpu_mode: None,
        },
    );
    let mut entry = Model::new(name.to_string(), vec![replica], vec![placement]);
    entry.active = Some(placement);
    core.models.insert(model, entry);
    let generation = core.next_generation();
    core.replicas.get_mut(&replica).expect("the engine").state = ReplicaState::Resident {
        placement: Some(placement),
        generation,
        pid: Some(4242),
        draining: None,
        drain_deadline: None,
    };
    core.residents.push(model);
    core.current = Some(model);
    (model, replica)
}

/// The map the actor is spawned with, over one shared engine (actor.rs).
fn one_backend(replica: ReplicaId, engine: Arc<dyn ReplicaBackend>) -> BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> {
    let mut backends = BTreeMap::new();
    backends.insert(replica, engine);
    backends
}

// ---------------------------------------------------------------------------
// 1. A load that succeeds: one start, one end, the paused-clock duration.
// ---------------------------------------------------------------------------

/// The engine's start is held on the fake's gate while the test runs the
/// paused clock 2.5 s, then released: the end line measures the actor's clock,
/// so it says the 2.5 s exactly (SWAPLOG r1: "use the actor's clock, so
/// paused-clock tests give exact durations").
#[tokio::test(start_paused = true)]
async fn a_successful_load_says_one_start_and_one_end_line() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A", cards(&[0, 1]));
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("A").gate_start(Arc::clone(&gate)).build());
    let handle = Router::spawn(core, one_backend(replica, engine), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the join is accepted");
    drive().await;

    // The start is written and the engine's start is held; the clock runs
    // 2.5 s under it, then the engine answers.
    tokio::time::advance(Duration::from_secs_f64(2.5)).await;
    gate.release();
    drive().await;

    let reply = settle(waiter).await.expect("the load is answered");
    assert!(
        matches!(reply, Reply::Granted { .. }),
        "the loaded model grants: {reply:?}"
    );
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: load A replica 1 cards [0, 1] for -",
            "swap end: load A replica 1 cards [0, 1] for - after 2.5 s: ok",
        ],
        "one start and one end, the end carrying the paused-clock duration"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 2, "one start and one end");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("0, 1")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("0, 1")),
            ("for_model", json!("-")),
            ("duration_s", json!(2.5)),
            ("result", json!("ok")),
        ],
    );
    assert_paired(&messages);
    assert!(
        text.contains("flowtilla::swap"),
        "the lines are filterable by target: {text}"
    );

    handle.stop().await.expect("the actor stops");
}

// ---------------------------------------------------------------------------
// 2. A load whose engine fails: the end line says `failed:`.
// ---------------------------------------------------------------------------

/// The engine refuses the start (`fail_start`): the end line carries the
/// outcome's message - the engine's death note - on one line (SWAPLOG r1).
#[tokio::test(start_paused = true)]
async fn a_load_whose_engine_fails_says_failed_with_the_outcome_message() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A", None);
    let engine = Arc::new(FakeBackend::builder("A").fail_start("the weights are corrupt").build());
    let handle = Router::spawn(core, one_backend(replica, engine), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the join is accepted");
    drive().await;

    let reply = settle(waiter).await.expect("the failed load is answered");
    assert!(
        matches!(reply, Reply::Failed { .. } | Reply::Error { .. }),
        "the failed load is refused, not granted: {reply:?}"
    );
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: load A replica 1 cards [] for -",
            "swap end: load A replica 1 cards [] for - after 0.0 s: failed: the weights are corrupt",
            "swap start: load A replica 1 cards [] for -",
            "swap end: load A replica 1 cards [] for - after 0.0 s: failed: the weights are corrupt",
        ],
        "the end line carries the outcome's message; the core's bounded restart \
         (try 1 of 2) says its own start and end, each end paired with its start"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 4, "the bounded restart says two start/end pairs");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("failed")),
            ("error", json!("the weights are corrupt")),
        ],
    );
    assert_fields(
        &events[2],
        &[
            ("event", json!("start")),
            ("op", json!(2)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[3],
        &[
            ("event", json!("end")),
            ("op", json!(2)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("failed")),
            ("error", json!("the weights are corrupt")),
        ],
    );
    assert_paired(&messages);

    handle.stop().await.expect("the actor stops");
}

// ---------------------------------------------------------------------------
// 3. An op past its deadline: the overrun's end line says `failed:`.
// ---------------------------------------------------------------------------

/// The engine's start never answers (held on a gate nobody releases) and the
/// test runs the paused clock past the op's deadline: the actor's own bound
/// stops the effect task and reports it failed (`op_overrun`), and that is the
/// end line's `failed:` message (design.md §3.3, SWAPLOG r1).
#[tokio::test(start_paused = true)]
async fn an_op_past_its_deadline_says_failed_with_the_overrun_message() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A", None);
    let gate = Gate::new();
    let engine = Arc::new(FakeBackend::builder("A").gate_start(Arc::clone(&gate)).build());
    let handle = Router::spawn(core, one_backend(replica, engine), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the join is accepted");
    drive().await;

    // Past the op's deadline: the actor's bound stops the effect task.
    tokio::time::advance(bounds::OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    let reply = settle(waiter).await.expect("the dead op's turn is answered");
    assert!(
        matches!(reply, Reply::Failed { .. } | Reply::Error { .. }),
        "the overrun's turn is refused, not granted: {reply:?}"
    );
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: load A replica 1 cards [] for -",
            "swap end: load A replica 1 cards [] for - after 1801.0 s: failed: the actor ran the op past its deadline and stopped the effect task: op OpId(1) on replica ReplicaId(1) (Load)",
        ],
        "the end line carries the overrun's outcome message"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 2, "one start and one end");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(1801.0)),
            ("result", json!("failed")),
            (
                "error",
                json!("the actor ran the op past its deadline and stopped the effect task: op OpId(1) on replica ReplicaId(1) (Load)"),
            ),
        ],
    );
    assert_paired(&messages);

    handle.stop().await.expect("the actor stops");
}

// ---------------------------------------------------------------------------
// 4. A swap: the ending model's lines say the swap's target, the loading
//    model's say `-`.
// ---------------------------------------------------------------------------

/// A request for model B while model A is resident swaps: A's engine ends and
/// B loads. A's lines carry `for B` (the swap under way's target is not A),
/// B's lines carry `for -` (the target IS B); A's cards read its placement,
/// B's its own cards (SWAPLOG r1's field rules).
#[tokio::test(start_paused = true)]
async fn a_swap_says_the_target_on_the_ending_model_and_a_dash_on_the_loading_one() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config::default());
    let (model_a, replica_a) = resident_on_placement(&mut core, "A", cards(&[0, 1]));
    let (model_b, replica_b) = cold_model(&mut core, "B", cards(&[2]));
    let engine_a = Arc::new(FakeBackend::builder("A").build());
    let engine_b = Arc::new(FakeBackend::builder("B").build());
    let mut backends = one_backend(replica_a, engine_a);
    backends.insert(replica_b, engine_b);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model_b, true, false, None, String::new())
        .expect("the join is accepted");
    drive().await;

    let reply = settle(waiter).await.expect("the swap is answered");
    assert!(
        matches!(reply, Reply::Granted { replica, .. } if replica == replica_b),
        "the swap's request grants on B's engine: {reply:?}"
    );
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: unload A replica 1 cards [0, 1] for B",
            "swap end: unload A replica 1 cards [0, 1] for B after 0.0 s: ok",
            "swap start: load B replica 2 cards [2] for -",
            "swap end: load B replica 2 cards [2] for - after 0.0 s: ok",
        ],
        "A's lines say `for B`, B's say `for -`; A's cards read its placement"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 4, "the swap says one start/end pair per model");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("unload")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("0, 1")),
            ("for_model", json!("B")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("unload")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("0, 1")),
            ("for_model", json!("B")),
            ("duration_s", json!(0.0)),
            ("result", json!("ok")),
        ],
    );
    assert_fields(
        &events[2],
        &[
            ("event", json!("start")),
            ("op", json!(2)),
            ("kind", json!("load")),
            ("model", json!("B")),
            ("replica", json!(2)),
            ("cards", json!("2")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[3],
        &[
            ("event", json!("end")),
            ("op", json!(2)),
            ("kind", json!("load")),
            ("model", json!("B")),
            ("replica", json!(2)),
            ("cards", json!("2")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("ok")),
        ],
    );
    assert_paired(&messages);
    assert!(
        text.contains("flowtilla::swap"),
        "the lines are filterable by target: {text}"
    );
    assert_ne!(model_a, model_b, "the two models are distinct");

    handle.stop().await.expect("the actor stops");
}

// ---------------------------------------------------------------------------
// 4b. A swap with the model cache on: the old parks, and the line says `park`.
// ---------------------------------------------------------------------------

/// With the model cache on a swap *parks* the old instead of ending it (S7,
/// R3.2): the old's lines say `park` with the swap's target, and the loading
/// model's say `load` with `-` (SWAPLOG r1's kind word for `OpKind::Park`).
#[tokio::test(start_paused = true)]
async fn a_swap_with_the_cache_on_parks_the_old_and_says_park() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config {
        cache_mib: 10_000,
        ..Config::default()
    });
    let (model_a, replica_a) = cold_model(&mut core, "A", cards(&[0, 1]));
    let (model_b, replica_b) = cold_model(&mut core, "B", cards(&[2]));
    let engine_a = Arc::new(FakeBackend::builder("A").can_park(true).build());
    let engine_b = Arc::new(FakeBackend::builder("B").build());
    let mut backends = one_backend(replica_a, engine_a);
    backends.insert(replica_b, engine_b);
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    // A loads first: its engine is up, so the swap has an engine to park.
    let turn_a = handle.ids().next_turn();
    let waiter = handle
        .join(turn_a, model_a, true, false, None, String::new())
        .expect("the join is accepted");
    let reply = settle(waiter).await.expect("the load is answered");
    assert!(matches!(reply, Reply::Granted { .. }), "A loads: {reply:?}");
    // The control of a swap is busy while a turn is in flight (E1's rule for
    // the swap too): the turn leaves before B's request opens the swap.
    handle.leave(turn_a).expect("the turn leaves");
    drive().await;

    // B's request swaps: A parks (the cache is on), B loads.
    let turn_b = handle.ids().next_turn();
    let waiter = handle
        .join(turn_b, model_b, true, false, None, String::new())
        .expect("the join is accepted");
    let reply = settle(waiter).await.expect("the swap is answered");
    assert!(
        matches!(reply, Reply::Granted { replica, .. } if replica == replica_b),
        "the swap's request grants on B's engine: {reply:?}"
    );
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: load A replica 1 cards [0, 1] for -",
            "swap end: load A replica 1 cards [0, 1] for - after 0.0 s: ok",
            "swap start: park A replica 1 cards [0, 1] for B",
            "swap end: park A replica 1 cards [0, 1] for B after 0.0 s: ok",
            "swap start: load B replica 2 cards [2] for -",
            "swap end: load B replica 2 cards [2] for - after 0.0 s: ok",
        ],
        "the cache-on swap parks the old: `park` with the target, then `load` with `-`"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 6, "the load, the park and the load each say a pair");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("0, 1")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("0, 1")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("ok")),
        ],
    );
    assert_fields(
        &events[2],
        &[
            ("event", json!("start")),
            ("op", json!(2)),
            ("kind", json!("park")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("0, 1")),
            ("for_model", json!("B")),
        ],
    );
    assert_fields(
        &events[3],
        &[
            ("event", json!("end")),
            ("op", json!(2)),
            ("kind", json!("park")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("0, 1")),
            ("for_model", json!("B")),
            ("duration_s", json!(0.0)),
            ("result", json!("ok")),
        ],
    );
    assert_fields(
        &events[4],
        &[
            ("event", json!("start")),
            ("op", json!(3)),
            ("kind", json!("load")),
            ("model", json!("B")),
            ("replica", json!(2)),
            ("cards", json!("2")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[5],
        &[
            ("event", json!("end")),
            ("op", json!(3)),
            ("kind", json!("load")),
            ("model", json!("B")),
            ("replica", json!(2)),
            ("cards", json!("2")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("ok")),
        ],
    );
    assert_paired(&messages);

    handle.stop().await.expect("the actor stops");
}

// ---------------------------------------------------------------------------
// 5. A sleep and a wake: the `sleep` and `wake` kind words.
// ---------------------------------------------------------------------------

/// The external sleep control of a loaded model: the fake backend supports
/// both halves (`can_sleep`), so the `sleep` and `wake` lines are driven end
/// to end - the sleep's op ends the engine asleep, the wake's brings it back,
/// and each says its own kind word (SWAPLOG r1, OpKind::WakeFromSleep = wake).
#[tokio::test(start_paused = true)]
async fn a_sleep_and_a_wake_say_their_kind_words() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A", None);
    let engine = Arc::new(FakeBackend::builder("A").can_sleep(true).build());
    let handle = Router::spawn(core, one_backend(replica, engine), None, Hooks::logging());

    // Load the model so its engine is up to be put to sleep (E1's resident).
    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the join is accepted");
    let reply = settle(waiter).await.expect("the load is answered");
    assert!(matches!(reply, Reply::Granted { .. }), "the model loads: {reply:?}");
    // The control is busy while a turn is in flight (E1): the turn leaves.
    handle.leave(turn).expect("the turn leaves");
    drive().await;

    // The sleep: one `sleep` start and end.
    let sleeper = handle.sleep_control(false).expect("the sleep control is accepted");
    let reply = settle(sleeper).await.expect("the sleep is answered");
    assert!(matches!(reply, Reply::Slept { .. }), "the control answers: {reply:?}");
    drive().await;

    // The wake: one `wake` start and end.
    let waker = handle.sleep_control(true).expect("the wake control is accepted");
    let reply = settle(waker).await.expect("the wake is answered");
    assert!(matches!(reply, Reply::Slept { .. }), "the control answers: {reply:?}");
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: load A replica 1 cards [] for -",
            "swap end: load A replica 1 cards [] for - after 0.0 s: ok",
            "swap start: sleep A replica 1 cards [] for -",
            "swap end: sleep A replica 1 cards [] for - after 0.0 s: ok",
            "swap start: wake A replica 1 cards [] for -",
            "swap end: wake A replica 1 cards [] for - after 0.0 s: ok",
        ],
        "the sleep and the wake each say their kind word"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 6, "the load, the sleep and the wake each say a pair");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("ok")),
        ],
    );
    assert_fields(
        &events[2],
        &[
            ("event", json!("start")),
            ("op", json!(2)),
            ("kind", json!("sleep")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[3],
        &[
            ("event", json!("end")),
            ("op", json!(2)),
            ("kind", json!("sleep")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("ok")),
        ],
    );
    assert_fields(
        &events[4],
        &[
            ("event", json!("start")),
            ("op", json!(3)),
            ("kind", json!("wake")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[5],
        &[
            ("event", json!("end")),
            ("op", json!(3)),
            ("kind", json!("wake")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("ok")),
        ],
    );
    assert_paired(&messages);

    handle.stop().await.expect("the actor stops");
}

// ---------------------------------------------------------------------------
// 6. The no-backend early report: the end line says `failed:`.
// ---------------------------------------------------------------------------

/// An op the actor starts with no backend wired for the replica: `spawn_op`
/// reports it failed at once through the same `Event::OpDone` path, and the
/// end line carries that message (the path list's #1, SWAPLOG r1).
#[tokio::test(start_paused = true)]
async fn an_op_with_no_backend_says_failed_with_the_no_backend_message() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, _replica) = cold_model(&mut core, "A", None);
    let handle = Router::spawn(core, BTreeMap::new(), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the join is accepted");
    drive().await;

    let reply = settle(waiter).await.expect("the backend-less op is answered");
    assert!(
        matches!(reply, Reply::Failed { .. } | Reply::Error { .. }),
        "the backend-less op's turn is refused, not granted: {reply:?}"
    );
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: load A replica 1 cards [] for -",
            "swap end: load A replica 1 cards [] for - after 0.0 s: failed: no backend was wired for replica ReplicaId(1)",
        ],
        "the end line carries the no-backend message"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 2, "one start and one end");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(0.0)),
            ("result", json!("failed")),
            ("error", json!("no backend was wired for replica ReplicaId(1)")),
        ],
    );
    assert_paired(&messages);

    handle.stop().await.expect("the actor stops");
}

// ---------------------------------------------------------------------------
// 7. A lost op (SWAPLOG r4): an effect task that dies without reporting - the
//    task's own id names the op, so the start ends with the `lost:` error
//    keyed on the task's death.
// ---------------------------------------------------------------------------

/// The guard the dying engine's start future holds: the actor's bound drops
/// the op future where it stands (design.md §3.3), and the guard's drop is a
/// panic - outside the op task's panic catch, which covers the poll and not
/// the drop - so the task dies with a JoinError instead of reporting its op.
/// That is the dead-task arm (`Inbox::EffectTask`'s `Err`): the `JoinError`
/// names the task, and the actor's `swap_task` map turns the task's id back
/// into the op, so the helper ends the op's `swap_log` record as lost there
/// (SWAPLOG r4 - keyed on the task's death, not on the core's table).
struct DyingOnDrop;

impl Drop for DyingOnDrop {
    fn drop(&mut self) {
        panic!("the effect task died holding its op's start");
    }
}

/// An engine whose start never answers: the future parks, and the actor's
/// bound drops it - the drop is the panic above, so the op task dies instead
/// of reporting. Every other call is the supervision tests' minimal engine.
struct DyingEngine;

impl Backend for DyingEngine {
    fn start(
        &self,
        _spec: &LaunchSpec,
        _generation: EngineGeneration,
        _on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        async move {
            let _guard = DyingOnDrop;
            std::future::pending::<EngineResult<Ready>>().await
        }
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("this engine does not park")) }
    }

    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("this engine does not sleep")) }
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        std::future::pending::<Exit>()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new().with_can_unload(true)
    }

    fn death_note(&self) -> Option<String> {
        None
    }

    fn weights_bytes(&self) -> Option<u64> {
        None
    }

    fn launch_fingerprint(&self) -> String {
        "swap-log dying".to_string()
    }
}

/// The dead task's op (SWAPLOG r4): the engine's start parks, the actor's
/// bound drops it where it stands, and the drop's panic kills the task - so
/// no `OpDone` ever comes for the op. The `JoinError` names the dead task and
/// the actor's `swap_task` map turns its id back into the op, so the helper
/// ends the start as a failed end with the `lost:` error keyed on the task's
/// own death - whatever the core did to its op table - and the turn the op ran
/// for is answered with the worker error's failure.
#[tokio::test(start_paused = true)]
async fn a_dead_effect_task_leaves_its_start_saying_the_lost_end() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A", None);
    let engine = Arc::new(DyingEngine);
    let handle = Router::spawn(core, one_backend(replica, engine), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the join is accepted");
    drive().await;

    // Past the op's deadline: the actor's bound drops the start future where
    // it stands, the drop's panic kills the task, and the JoinError the reap
    // sees ends the op's start as lost.
    tokio::time::advance(bounds::OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    let reply = settle(waiter).await.expect("the dead op's turn is answered");
    assert!(
        matches!(reply, Reply::Failed { .. } | Reply::Error { .. }),
        "the dead op's turn is refused, not granted: {reply:?}"
    );
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: load A replica 1 cards [] for -",
            "swap end: load A replica 1 cards [] for - after 1801.0 s: failed: lost: the op's task died without a report: task 2 panicked with message \"the effect task died holding its op's start\"",
        ],
        "one start and one end, the end the task's own death writes for the op nobody reported"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 2, "one start and one end");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(1801.0)),
            ("result", json!("failed")),
            (
                "error",
                json!("lost: the op's task died without a report: task 2 panicked with message \"the effect task died holding its op's start\""),
            ),
        ],
    );
    assert_paired(&messages);

    handle.stop().await.expect("the actor stops");
}

// ---------------------------------------------------------------------------
// 8. The r3 review's race (SWAPLOG r4): an op the core's deadline sweep took
//    out of its table while its task was still running - the task's later
//    OpDone is the real end, never a `lost:` one.
// ---------------------------------------------------------------------------

/// An engine whose start never answers: the future parks, and nothing inside
/// it wakes - no gate's polling loop, no timer of its own. That is what the
/// race test below needs: a gated `FakeBackend` cannot stand in here, because
/// the gate polls on a 10 ms tokio timeout, and at the deadline's clock jump
/// that 10 ms timer wakes the op task ahead of the actor's 50 ms beat, so the
/// task always finishes before the actor's `Tick` ever gets a poll. With this
/// engine the only timers due at the jump are the actor's beat (the earlier)
/// and the op task's own bound (armed at the task's first poll - the instant
/// of the spawn - so exactly the op's deadline). The bound drops the parked
/// future cleanly at the deadline - unlike [`DyingEngine`], nothing panics on
/// the drop - so the task ends by reporting the overrun: alive until the very
/// end, which is the point. Every other call is the supervision tests' minimal
/// engine.
struct SilentEngine;

impl Backend for SilentEngine {
    fn start(
        &self,
        _spec: &LaunchSpec,
        _generation: EngineGeneration,
        _on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        std::future::pending::<EngineResult<Ready>>()
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn park(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("this engine does not park")) }
    }

    fn wake(&self, _free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn sleep(&self, _fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        async { Err(EngineError::Unsupported("this engine does not sleep")) }
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        async { Ok(()) }
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        std::future::pending::<Exit>()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new().with_can_unload(true)
    }

    fn death_note(&self) -> Option<String> {
        None
    }

    fn weights_bytes(&self) -> Option<u64> {
        None
    }

    fn launch_fingerprint(&self) -> String {
        "swap-log silent".to_string()
    }
}

/// The r3 review's race (SWAPLOG r4): the core's deadline sweep takes an op
/// out of the table while its effect task is still running and will still
/// report - "not in `core.ops`" does not mean "the task is gone". The clock
/// runs past the op's deadline: the actor's beat - the earlier of the two
/// timers due - fires first, so the actor takes its `Timer` branch while the
/// op task is still parked, and the core's sweep removes the op and answers
/// the turn with the overrun. The op task is polled next: its own bound fires
/// in that poll, and its late `OpDone` carries the overrun failure. That
/// `OpDone` is the end - r4 keys the lost end on the task's death, and this
/// task did not die, it reported - so the start ends with the failure the
/// report carried, never with a `lost:` one (r3's end-of-`on_event` sweep
/// wrote `lost:` here and dropped the report the task carried). The turn is
/// answered by the `Tick` itself - the turn's queue deadline and the op's
/// deadline are the same 1800 s, and `on_tick` answers queued turns before the
/// op sweep delivers the overrun - and the stale report's "finished after it
/// was gone" is the ordering's proof: the `OpDone` reached the core after the
/// sweep had already taken the op out of its table.
#[tokio::test(start_paused = true)]
async fn an_op_done_after_the_core_swept_it_is_the_real_end_not_lost() {
    let (_guard, rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core, "A", None);
    let engine = Arc::new(SilentEngine);
    let handle = Router::spawn(core, one_backend(replica, engine), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle
        .join(turn, model, true, false, None, String::new())
        .expect("the join is accepted");
    drive().await;

    // Past the op's deadline: the actor's beat is due before the op task's
    // bound, so the sweep runs first and the report the task carries
    // afterwards is late - the race the review found.
    tokio::time::advance(bounds::OP_DEADLINE + Duration::from_secs(1)).await;
    drive().await;

    let reply = settle(waiter).await.expect("the swept op's turn is answered");
    assert!(
        matches!(reply, Reply::Failed { .. } | Reply::Error { .. }),
        "the swept op's turn is refused, not granted: {reply:?}"
    );
    drive().await;

    let text = captured_text(&rx);
    let messages = swap_messages(&text);
    assert_eq!(
        messages,
        vec![
            "swap start: load A replica 1 cards [] for -",
            "swap end: load A replica 1 cards [] for - after 1801.0 s: failed: the actor ran the op past its deadline and stopped the effect task: op OpId(1) on replica ReplicaId(1) (Load)",
        ],
        "one start and one end, the end the task's late report carries - not a `lost:` one"
    );
    let events = swap_events(&text);
    assert_eq!(events.len(), 2, "one start and one end");
    assert_fields(
        &events[0],
        &[
            ("event", json!("start")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
        ],
    );
    assert_fields(
        &events[1],
        &[
            ("event", json!("end")),
            ("op", json!(1)),
            ("kind", json!("load")),
            ("model", json!("A")),
            ("replica", json!(1)),
            ("cards", json!("")),
            ("for_model", json!("-")),
            ("duration_s", json!(1801.0)),
            ("result", json!("failed")),
            (
                "error",
                json!("the actor ran the op past its deadline and stopped the effect task: op OpId(1) on replica ReplicaId(1) (Load)"),
            ),
        ],
    );
    assert!(
        !messages[1].contains("lost"),
        "the end is the report the task carried, not a lost one: {messages:?}"
    );
    assert_paired(&messages);
    // The ordering the race is about, in the core's own line: the report
    // reached the core after the sweep had taken the op out of the table.
    assert!(
        text.contains("finished after it was gone"),
        "the op's report arrived after the sweep took the op: {text}"
    );

    handle.stop().await.expect("the actor stops");
}
