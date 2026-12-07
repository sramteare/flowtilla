//! Tests of `FakeBackend`'s switches: the behaviours the Python fakes give the
//! router tests (`SwapEngine`, `UpThenFail`, `StuckEngine`, `NoUnload`,
//! `ParkEngine`, `ParkedEngine`, `ControlledEngine`).

// Test targets may panic the test on a failed expectation: the workspace bans
// `unwrap`/`expect` only in shipped code (`docs/plan.md` §7, same allow as
// `crates/flowtilla-workspace-checks/src/lib.rs`).
// The shared fixture event log and pids need a plain std mutex (see the
// note in `flowtilla_engine::fake_api`).
#![allow(clippy::disallowed_types)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

mod common;

use common::{spec, swallow};
use flowtilla_engine::backend::Backend;
use flowtilla_engine::backend::Spawned;
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::outcome::EngineError;

/// The spawn report of `serve/tests/test_router.py::SwapEngine` (adapted: the
/// pid/generation report has no Python event, the start event does).
#[tokio::test]
async fn start_records_and_reports_spawn_then_ready() {
    let spawned = Arc::new(Mutex::new(Vec::<Spawned>::new()));
    let seen = Arc::clone(&spawned);
    let be = FakeBackend::builder("A").build();
    let ready = be
        .start(&spec("A", &[0]), Box::new(move |s| seen.lock().unwrap().push(s)))
        .await;
    let ready = ready.expect("start ok");
    assert_eq!(ready.max_context, 4096);
    assert_eq!(ready.slots, 1);
    assert_eq!(ready.info, BTreeMap::new());
    let seen = spawned.lock().unwrap();
    assert_eq!(seen.len(), 1);
    assert!(seen[0].pid > 0);
    assert_eq!(seen[0].generation, 1);
    assert!(be.is_up());
    assert_eq!(be.log().tuples(), vec![("start".to_string(), "A".to_string())]);
}

/// Python: adapted: `SwapEngine` with `fail` set (`serve/tests/test_router.py`):
/// the start is recorded, then raises `EngineStartError`, and the engine stays down.
#[tokio::test]
async fn fail_start_is_recorded_and_leaves_it_down() {
    let be = FakeBackend::builder("A").fail_start("boom").build();
    let err = be.start(&spec("A", &[]), swallow()).await;
    assert!(matches!(&err, Err(EngineError::Start(m)) if m == "boom"));
    assert!(!be.is_up());
    assert_eq!(be.log().tuples(), vec![("start".to_string(), "A".to_string())]);
}

/// Python: adapted: `UpThenFail` of `serve/tests/test_router.py`: the process
/// is running when the load raises.
#[tokio::test]
async fn up_then_fail_comes_up_then_fails() {
    let be = FakeBackend::builder("A").fail_start_after_spawn("up then boom").build();
    let err = be.start(&spec("A", &[]), swallow()).await;
    assert!(matches!(&err, Err(EngineError::Start(m)) if m == "up then boom"));
    assert!(be.is_up());
}

/// Python: adapted: `StuckEngine` of `serve/tests/test_router.py`: comes up,
/// fails its start anyway, and then refuses to be ended (`EngineStuck`).
#[tokio::test]
async fn stuck_engine_refuses_to_be_ended() {
    let be = FakeBackend::builder("A")
        .fail_start_after_spawn("the weights are corrupt")
        .unload_stuck()
        .build();
    let err = be.start(&spec("A", &[]), swallow()).await;
    assert!(err.is_err());
    let err = be.unload().await.expect_err("unload must fail");
    assert!(matches!(err, EngineError::Stuck { .. }));
    assert!(err.to_string().contains("still releasing"));
    assert!(be.is_up());
    assert_eq!(be.log().tuples(), vec![("start".to_string(), "A".to_string())]);
}

/// Python: adapted: `NoUnload` of `serve/tests/test_router.py`: the engine has
/// no `unload`, so the router cannot end the replica ("stuck").
#[tokio::test]
async fn no_unload_capability_fails_stuck() {
    let be = FakeBackend::builder("A").can_unload(false).build();
    assert!(!be.capabilities().can_unload);
    let err = be.unload().await.expect_err("no unload");
    assert!(matches!(err, EngineError::Stuck { .. }));
    assert!(err.to_string().contains("still releasing"));
}

/// Python: adapted: `unload` of `SwapEngine` (`serve/tests/test_router.py`):
/// the end is recorded and the engine is down.
#[tokio::test]
async fn unload_records_the_end() {
    let be = FakeBackend::builder("A").build();
    be.start(&spec("A", &[]), swallow()).await.expect("up");
    be.unload().await.expect("down");
    assert!(!be.is_up());
    assert_eq!(be.starts(), 1);
    assert_eq!(be.unloads(), 1);
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "A".to_string()),
            ("end".to_string(), "A".to_string()),
        ]
    );
}

/// Python: adapted: `ParkEngine` of `serve/tests/test_parking.py`: sleep and
/// wake are recorded; sleeping reports the RAM and per-card figures.
#[tokio::test]
async fn park_measures_and_wake_records() {
    let be = FakeBackend::builder("P")
        .can_park(true)
        .ram_mib(16)
        .footprint(vec![(0, 7)])
        .build();
    be.start(&spec("P", &[0]), swallow()).await.expect("up");
    let parked = be.park().await.expect("parked");
    assert_eq!(parked.ram_mib, Some(16));
    assert_eq!(parked.footprint_mib, vec![(0, 7)]);
    assert!(be.is_parked());
    be.wake(&[(0, 40 * 1024)]).await.expect("wake");
    assert!(!be.is_parked());
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "P".to_string()),
            ("park".to_string(), "P".to_string()),
            ("wake".to_string(), "P".to_string()),
        ]
    );
}

/// Python: adapted: the unmeasured engine of `serve/tests/test_parking.py`
/// (`test_parking.py:113` family): held RAM `None` -> nothing is guessed.
#[tokio::test]
async fn unmeasured_park_holds_no_ram_number() {
    let be = FakeBackend::builder("U").can_park(true).ram_mib(None).build();
    be.start(&spec("U", &[]), swallow()).await.expect("up");
    let parked = be.park().await.expect("parked");
    assert_eq!(parked.ram_mib, None);
}

/// Python: adapted: `ParkedEngine` of `serve/tests/test_router.py`: its wake
/// raises `WakeBlocked` until `wake_ok`; the engine stays asleep untouched.
#[tokio::test]
async fn blocked_wake_keeps_it_parked() {
    let be = FakeBackend::builder("W")
        .can_park(true)
        .ram_mib(64)
        .footprint(vec![(1, 64)])
        .wake_blocked(true)
        .build();
    be.start(&spec("W", &[1]), swallow()).await.expect("up");
    be.park().await.expect("parked");
    let err = be.wake(&[(1, 2)]).await.expect_err("blocked");
    assert!(matches!(
        err,
        EngineError::WakeBlocked {
            card: 1,
            need_mib: 64,
            free_mib: 2
        }
    ));
    assert!(err.to_string().contains("held by another program"));
    assert!(be.is_parked());
    be.release_wake();
    be.wake(&[(1, 2)]).await.expect("now ok");
    assert!(!be.is_parked());
}

/// Python: adapted: `ParkedEngine.discard` of `serve/tests/test_router.py`:
/// the evict is recorded, then the engine is ended.
#[tokio::test]
async fn evict_ends_a_parked_replica() {
    let be = FakeBackend::builder("E").can_park(true).build();
    be.start(&spec("E", &[0]), swallow()).await.expect("up");
    be.park().await.expect("parked");
    be.evict().await.expect("evicted");
    assert!(!be.is_up());
    assert!(!be.is_parked());
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "E".to_string()),
            ("park".to_string(), "E".to_string()),
            ("evict".to_string(), "E".to_string()),
            ("end".to_string(), "E".to_string()),
        ]
    );
}

/// Python: adapted: `ParkEngine.discard` of `serve/tests/test_parking.py`:
/// only the evict is recorded, the process bookkeeping stays with `close`.
#[tokio::test]
async fn evict_can_record_alone() {
    let be = FakeBackend::builder("E").can_park(true).evict_ends(false).build();
    be.start(&spec("E", &[0]), swallow()).await.expect("up");
    be.park().await.expect("parked");
    be.evict().await.expect("evicted");
    assert!(be.is_up());
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "E".to_string()),
            ("park".to_string(), "E".to_string()),
            ("evict".to_string(), "E".to_string()),
        ]
    );
}

/// Python: adapted: `SwapEngine.can_sleep` answering `False` in
/// `serve/tests/test_router.py`: `Service.sleep` answers "unsupported".
#[tokio::test]
async fn sleep_without_the_capability_is_unsupported() {
    let be = FakeBackend::builder("A").build();
    be.start(&spec("A", &[]), swallow()).await.expect("up");
    let err = be.sleep().await.expect_err("no sleep");
    assert!(matches!(err, EngineError::Unsupported("sleep")));
    assert!(err.to_string().contains("unsupported"));
    let err = be.park().await.expect_err("no park");
    assert!(matches!(err, EngineError::Unsupported("park")));
}

/// Python: adapted: `SleepyEngine` of `serve/tests/test_sleep.py` and
/// `ControlledEngine` of `serve/tests/test_sleep_control.py`: sleeping and
/// waking count, the engine stays up asleep.
#[tokio::test]
async fn sleep_and_wake_from_sleep() {
    let be = FakeBackend::builder("S").can_sleep(true).build();
    be.start(&spec("S", &[]), swallow()).await.expect("up");
    be.sleep().await.expect("asleep");
    assert!(be.is_asleep());
    assert!(be.is_up());
    be.wake_from_sleep().await.expect("awake");
    assert!(!be.is_asleep());
    assert_eq!(be.sleeps(), 1);
    assert_eq!(be.wakes(), 1);
}

/// Python: adapted: `ControlledEngine.discard` of
/// `serve/tests/test_sleep_control.py`: discards count.
#[tokio::test]
async fn evict_counts() {
    let be = FakeBackend::builder("C").can_sleep(true).build();
    be.start(&spec("C", &[]), swallow()).await.expect("up");
    be.sleep().await.expect("asleep");
    be.evict().await.expect("evicted");
    assert_eq!(be.evicts(), 1);
    assert!(!be.is_up());
}

/// Python: adapted: `ProcessEngine.death_note` (`serve/engine/process.py`)
/// and the launch config identity (`replica.spawn` in `serve/router.py`).
#[tokio::test]
async fn figures_come_from_the_builder() {
    let mut info = BTreeMap::new();
    info.insert("eos_ids".to_string(), "0,1".to_string());
    let be = FakeBackend::builder("A")
        .slots(4)
        .max_context(32_768)
        .info(info)
        .weights_bytes(1234)
        .launch_fingerprint("fp-1")
        .death_note("the engine was killed by signal 11")
        .capabilities(Capabilities {
            can_unload: true,
            can_park: false,
            can_sleep: true,
            vision: true,
            memory_model: flowtilla_engine::capabilities::MemoryModel::MappedWeights,
            multi_card: vec![flowtilla_engine::capabilities::GpuModeSupport::Tensor],
        })
        .build();
    let ready = be.start(&spec("A", &[]), swallow()).await.expect("up");
    assert_eq!(ready.slots, 4);
    assert_eq!(ready.max_context, 32_768);
    assert_eq!(ready.info.get("eos_ids").map(String::as_str), Some("0,1"));
    assert_eq!(be.weights_bytes(), Some(1234));
    assert_eq!(be.launch_fingerprint(), "fp-1");
    assert_eq!(be.death_note().as_deref(), Some("the engine was killed by signal 11"));
    assert!(be.capabilities().vision);
    assert_eq!(
        be.capabilities().multi_card,
        vec![flowtilla_engine::capabilities::GpuModeSupport::Tensor]
    );
}

/// Python: adapted: `ProcessEngine.restart` reporting a new pid per spawn; the
/// pids differ across fakes of one test (`SwapEngine` instances sharing `log`).
#[tokio::test]
async fn pids_and_generations_per_spawn() {
    let log = flowtilla_engine::fake_api::FakeLog::new();
    let a = FakeBackend::builder("A").log(Arc::clone(&log)).build();
    let b = FakeBackend::builder("B").log(Arc::clone(&log)).build();
    let seen = Arc::new(Mutex::new(Vec::<Spawned>::new()));
    for be in [&a, &b, &a] {
        let sink = Arc::clone(&seen);
        let s = be
            .start(&spec("x", &[]), Box::new(move |sp| sink.lock().unwrap().push(sp)))
            .await;
        s.expect("up");
    }
    let seen = seen.lock().unwrap();
    assert_eq!(seen[0].generation, 1);
    assert_eq!(seen[2].generation, 2);
    assert_ne!(seen[0].pid, seen[1].pid);
    assert_ne!(seen[0].pid, seen[2].pid);
}
