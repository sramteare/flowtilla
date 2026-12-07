//! Tests of the `FakeBackend` test API: the shared event log, the gates
//! (bounded in real time, answering with an error), the one-shot faults and
//! the `generating` counters.

// Test targets may panic the test on a failed expectation: the workspace bans
// `unwrap`/`expect` only in shipped code (`docs/plan.md` §7, same allow as
// `crates/flowtilla-workspace-checks/src/lib.rs`).
// The gate tests time completions through a plain std mutex (see the note in
// `flowtilla_engine::fake_api`).
#![allow(clippy::disallowed_types)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::sync::{Arc, Mutex};
use std::time::Duration;

mod common;

use flowtilla_engine::backend::Backend;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::fake_api::{FakeLog, FaultInjector, FaultOp, Gate, GATE_WAIT_S};
use flowtilla_engine::outcome::EngineError;

use common::{gen, spec, swallow};

/// Python: adapted: the `events` list shared by every fake engine of one test
/// (`SwapEngine(self, name, log)` in `serve/tests/test_router.py`): the log
/// keeps the global order across fakes.
#[tokio::test]
async fn one_log_keeps_the_order_across_two_fakes() {
    let log = FakeLog::new();
    let a = FakeBackend::builder("A").log(Arc::clone(&log)).build();
    let b = FakeBackend::builder("B").log(Arc::clone(&log)).can_park(true).build();
    a.start(&spec("A", &[0]), gen(1), swallow()).await.expect("up");
    b.start(&spec("B", &[1]), gen(1), swallow()).await.expect("up");
    a.unload().await.expect("down");
    b.park(common::park_yes()).await.expect("parked");
    assert_eq!(
        log.tuples(),
        vec![
            ("start".to_string(), "A".to_string()),
            ("start".to_string(), "B".to_string()),
            ("end".to_string(), "A".to_string()),
            ("park".to_string(), "B".to_string()),
        ]
    );
}

/// Python: adapted: the card list `Placements.placed` gives each placement
/// (`serve/tests/test_router.py`): the start event carries the cards.
#[tokio::test]
async fn start_tuples_carry_the_cards() {
    let log = FakeLog::new();
    let a = FakeBackend::builder("A").log(Arc::clone(&log)).build();
    a.start(&spec("A", &[2, 3]), gen(1), swallow()).await.expect("up");
    assert_eq!(log.start_tuples(), vec![("A".to_string(), vec![2u32, 3u32])]);
}

/// Python: adapted: `GatedEngine` of `serve/tests/test_loading.py:27`:
/// `restart` waits for `go`; the reply waits for `release`.
#[tokio::test]
async fn a_held_start_waits_until_released() {
    let gate = Gate::new();
    let be = FakeBackend::builder("A").gate_start(Arc::clone(&gate)).build();
    let sp = spec("A", &[]);
    let done = Arc::new(Mutex::new(None));
    let seen = Arc::clone(&done);
    let t0 = std::time::Instant::now();
    let (r, ()) = tokio::join!(
        async {
            let r = be.start(&sp, gen(1), swallow()).await;
            *seen.lock().unwrap() = Some(t0.elapsed());
            r
        },
        async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            gate.release();
        }
    );
    r.expect("start completed after the release");
    let finished = done.lock().unwrap().unwrap_or_default();
    assert!(
        finished >= Duration::from_millis(15),
        "start ran past the gate: {finished:?}"
    );
    assert!(be.is_up());
}

/// Python: adapted: `test_loading.py`: a wake goes through the same gate; and
/// an unload of `test_router.py:1351` (`mock` of `unload`) needs the same hold.
#[tokio::test]
async fn a_held_unload_waits_until_released() {
    let gate = Gate::new();
    let be = FakeBackend::builder("A").gate_unload(Arc::clone(&gate)).build();
    be.start(&spec("A", &[]), gen(1), swallow()).await.expect("up");
    let done = Arc::new(Mutex::new(None));
    let seen = Arc::clone(&done);
    let t0 = std::time::Instant::now();
    let (r, ()) = tokio::join!(
        async {
            let r = be.unload().await;
            *seen.lock().unwrap() = Some(t0.elapsed());
            r
        },
        async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            gate.release();
        }
    );
    r.expect("unload completed");
    let finished = done.lock().unwrap().unwrap_or_default();
    assert!(
        finished >= Duration::from_millis(15),
        "unload ran past the gate: {finished:?}"
    );
    assert!(!be.is_up());
}

/// Python: adapted: the held `park` a RAM-room test needs
/// (`serve/tests/test_parking.py` holds the park to check the books between
/// the answer and the books).
#[tokio::test]
async fn a_held_park_waits_until_released() {
    let gate = Gate::new();
    let be = FakeBackend::builder("P")
        .can_park(true)
        .gate_park(Arc::clone(&gate))
        .build();
    be.start(&spec("P", &[]), gen(1), swallow()).await.expect("up");
    let done = Arc::new(Mutex::new(None));
    let seen = Arc::clone(&done);
    let t0 = std::time::Instant::now();
    let (r, ()) = tokio::join!(
        async {
            let r = be.park(common::park_yes()).await;
            *seen.lock().unwrap() = Some(t0.elapsed());
            r
        },
        async {
            tokio::time::sleep(Duration::from_millis(20)).await;
            gate.release();
        }
    );
    r.expect("park completed");
    let finished = done.lock().unwrap().unwrap_or_default();
    assert!(
        finished >= Duration::from_millis(15),
        "park ran past the gate: {finished:?}"
    );
    assert!(be.is_parked());
}

/// Python: adapted: the `gate.wait(10)` / `go.wait(10)` bounds: an unreleased
/// gate must not hang a test - after `GATE_WAIT_S` the operation answers
/// `TimedOut` (it does not panic).
#[test]
fn an_unreleased_gate_times_the_operation_out() {
    let gate = Gate::new();
    let handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();
        let be = FakeBackend::builder("A")
            .gate_start(Arc::clone(&gate))
            .gate_wait(Duration::from_millis(100))
            .build();
        let sp = spec("A", &[]);
        rt.block_on(be.start(&sp, gen(1), swallow()))
    });
    let err = handle
        .join()
        .expect("the held gate did not panic")
        .expect_err("the held gate must time the start out");
    assert!(
        matches!(&err, EngineError::TimedOut { op, after_s } if *op == "start" && *after_s == 0),
        "unexpected error: {err:?}"
    );
    assert_eq!(GATE_WAIT_S, 10);
}

/// Item 7: the bound runs on the real clock, not tokio's: under a paused
/// tokio clock an unreleased gate still takes the full bound (and then
/// answers), instead of resolving "instantly" with the fake clock's jump.
#[tokio::test(start_paused = true)]
async fn the_gate_bound_is_real_time_under_a_paused_clock() {
    let gate = Gate::new();
    let be = FakeBackend::builder("A")
        .gate_start(gate)
        .gate_wait(Duration::from_millis(150))
        .build();
    let sp = spec("A", &[]);
    let t0 = std::time::Instant::now();
    let err = be.start(&sp, gen(1), swallow()).await.expect_err("bound");
    assert!(matches!(err, EngineError::TimedOut { .. }), "unexpected error: {err:?}");
    assert!(
        t0.elapsed() >= Duration::from_millis(100),
        "the gate bound followed the paused tokio clock: {:?}",
        t0.elapsed()
    );
}

/// Python: adapted: `mock.Mock(side_effect=EngineStuck(...))` over `unload` in
/// `serve/tests/test_router.py`: one-shot faults, in order.
#[tokio::test]
async fn one_shot_faults_fail_the_next_op_only() {
    let faults = Arc::new(FaultInjector::new());
    let be = FakeBackend::builder("A").faults(Arc::clone(&faults)).build();
    faults.fail_next(FaultOp::Start, EngineError::Start("out of VRAM".to_string()));
    faults.fail_next(FaultOp::Unload, EngineError::Stuck { pid: 9 });
    let err = be
        .start(&spec("A", &[]), gen(1), swallow())
        .await
        .expect_err("injected");
    assert!(matches!(&err, EngineError::Start(m) if m == "out of VRAM"));
    be.start(&spec("A", &[]), gen(2), swallow()).await.expect("second ok");
    let err = be.unload().await.expect_err("injected");
    assert!(matches!(err, EngineError::Stuck { pid: 9 }));
    be.unload().await.expect("second ok");
}

/// Python: adapted: a park answered `Busy` the router retries
/// (`PARK_BUSY_WAIT_S`, `serve/router.py`): faults cover park and wake too.
#[tokio::test]
async fn faults_cover_park_and_wake() {
    let faults = Arc::new(FaultInjector::new());
    let be = FakeBackend::builder("P")
        .can_park(true)
        .faults(Arc::clone(&faults))
        .build();
    be.start(&spec("P", &[]), gen(1), swallow()).await.expect("up");
    faults.fail_next(FaultOp::Park, EngineError::Busy);
    let err = be.park(common::park_yes()).await.expect_err("busy");
    assert!(matches!(err, EngineError::Busy));
    be.park(common::park_yes()).await.expect("now parked");
    faults.fail_next(
        FaultOp::Wake,
        EngineError::WakeBlocked {
            short: vec![flowtilla_engine::outcome::ShortCard {
                card: 0,
                need_mib: 1,
                free_mib: 0,
                holders: Vec::new(),
            }],
        },
    );
    let err = be.wake(&[(0, 0)]).await.expect_err("blocked");
    assert!(matches!(err, EngineError::WakeBlocked { .. }));
    be.wake(&[(0, 0)]).await.expect("now awake");
}

/// Python: adapted: `SwapEngine.generate` raising `EngineDied` when the engine
/// is not up: a park of a down backend reports `Died`.
#[tokio::test]
async fn park_of_a_down_backend_dies() {
    let be = FakeBackend::builder("A").can_park(true).build();
    let err = be.park(common::park_yes()).await.expect_err("not up");
    assert!(matches!(err, EngineError::Died { .. }));
}

/// Python: adapted: `SwapEngine.generating` and the `("gen", ..)` /
/// `("done", ..)` events of `serve/tests/test_router.py`.
#[test]
fn generating_counters_and_events() {
    let be = FakeBackend::builder("A").build();
    assert_eq!(be.generating(), 0);
    be.begin_generate();
    assert_eq!(be.generating(), 1);
    be.begin_generate();
    assert_eq!(be.generating(), 2);
    be.end_generate();
    be.end_generate();
    assert_eq!(be.generating(), 0);
    assert_eq!(
        be.log().tuples(),
        vec![
            ("gen".to_string(), "A".to_string()),
            ("gen".to_string(), "A".to_string()),
            ("done".to_string(), "A".to_string()),
            ("done".to_string(), "A".to_string()),
        ]
    );
}

/// Python: adapted: a gate already released must not hold the next op
/// (`release.set()` of `SwapEngine.release`).
#[tokio::test]
async fn a_released_gate_never_holds() {
    let gate = Gate::new();
    gate.release();
    let be = FakeBackend::builder("A").gate_start(gate).build();
    be.start(&spec("A", &[]), gen(1), swallow()).await.expect("immediate");
}

/// Python: adapted: shared `events` list: two tests' logs stay apart.
#[test]
fn logs_of_separate_tests_do_not_share() {
    let one = FakeLog::new();
    let two = FakeLog::new();
    let a = FakeBackend::builder("A").log(Arc::clone(&one)).build();
    let b = FakeBackend::builder("B").log(Arc::clone(&two)).build();
    a.begin_generate();
    b.begin_generate();
    assert_eq!(one.tuples().len(), 1);
    assert_eq!(two.tuples().len(), 1);
    assert_eq!(one.tuples()[0].1, "A");
    assert_eq!(two.tuples()[0].1, "B");
}
