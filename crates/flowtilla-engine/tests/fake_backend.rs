//! Tests of `FakeBackend`'s switches: the behaviours the Python fakes give the
//! router tests (`SwapEngine`, `UpThenFail`, `StuckEngine`, `NoUnload`,
//! `ParkEngine`, `ParkedEngine`, `ControlledEngine`) plus the router's own
//! views: the pid tree, the exit report and the park refusal.

// The tests record spawn reports through a plain std mutex; the workspace ban
// of `clippy.toml` targets the router's state ownership (plan §7.4).
#![allow(clippy::disallowed_types)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use flowtilla_engine::backend::{Backend, Exit};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::outcome::EngineError;

mod common;

use common::{gen, park_no, park_yes, spec, swallow};

/// The spawn report of `serve/tests/test_router.py::SwapEngine` (adapted: the
/// pid/generation report has no Python event, the start event does). The
/// generation is the router's and is echoed, never counted here
/// (`docs/design.md` §4.1).
#[tokio::test]
async fn start_records_and_echoes_the_router_generation() {
    let spawned = Arc::new(Mutex::new(Vec::new()));
    let be = FakeBackend::builder("A").build();
    for _ in 0..2 {
        let seen = Arc::clone(&spawned);
        let ready = be
            .start(
                &spec("A", &[0]),
                gen(7),
                Box::new(move |s| seen.lock().unwrap().push(s)),
            )
            .await;
        ready.expect("start ok");
    }
    let seen = spawned.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert_eq!(seen[0].generation, gen(7));
    assert_eq!(seen[1].generation, gen(7));
    assert!(seen[0].pids[0] > 0);
    assert!(be.is_up());
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "A".to_string()),
            ("start".to_string(), "A".to_string())
        ]
    );
}

/// Python: adapted: `Router._own_pids` (`serve/router.py` L277-287): the
/// vision sidecar's pid belongs to the router too; `Spawned` reports the tree
/// with the main process first.
#[tokio::test]
async fn pids_report_the_tree_main_first() {
    let spawned = Arc::new(Mutex::new(Vec::new()));
    let be = FakeBackend::builder("A").sidecar_pid(4242).build();
    let seen = Arc::clone(&spawned);
    be.start(
        &spec("A", &[0]),
        gen(1),
        Box::new(move |s| seen.lock().unwrap().push(s)),
    )
    .await
    .expect("up");
    let seen = spawned.lock().unwrap();
    assert_eq!(seen[0].pids.len(), 2);
    assert_eq!(seen[0].pids[1], 4242);
}

/// Python: adapted: an engine that ends by itself (a CUDA abort): the router
/// learns of it once through `exited`, with the pid, the generation it was
/// started with, and the death note (`ProcessEngine.death_note`).
#[tokio::test]
async fn die_after_ready_reports_one_exit() {
    let be = FakeBackend::builder("A")
        .die_after_ready()
        .death_note("the engine was killed by signal 11")
        .build();
    be.start(&spec("A", &[]), gen(3), swallow()).await.expect("up");
    assert!(!be.is_up());
    let exit: Exit = be.exited().await;
    assert_eq!(exit.generation, gen(3));
    assert_eq!(exit.note, "the engine was killed by signal 11");
    assert!(exit.pid > 0);
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "A".to_string()),
            ("died".to_string(), "A".to_string()),
        ]
    );
}

/// Python: adapted: `mock` of a killed engine in `serve/tests/test_router.py`
/// (`kill` requested): `kill_now` ends it and `exited` resolves.
#[tokio::test]
async fn kill_now_ends_it_and_exited_resolves() {
    let be = FakeBackend::builder("A").build();
    be.start(&spec("A", &[]), gen(9), swallow()).await.expect("up");
    be.kill_now();
    assert!(!be.is_up());
    let exit = be.exited().await;
    assert_eq!(exit.generation, gen(9));
}

/// Python: adapted: `SwapEngine` with `fail` set (`serve/tests/test_router.py`):
/// the start is recorded, then raises `EngineStartError`, and the engine stays down.
#[tokio::test]
async fn fail_start_is_recorded_and_leaves_it_down() {
    let be = FakeBackend::builder("A").fail_start("boom").build();
    let err = be.start(&spec("A", &[]), gen(1), swallow()).await;
    assert!(matches!(&err, Err(EngineError::Start(m)) if m == "boom"));
    assert!(!be.is_up());
    assert_eq!(be.log().tuples(), vec![("start".to_string(), "A".to_string())]);
}

/// Python: adapted: `UpThenFail` of `serve/tests/test_router.py`: the process
/// is running when the load raises.
#[tokio::test]
async fn up_then_fail_comes_up_then_fails() {
    let be = FakeBackend::builder("A").fail_start_after_spawn("up then boom").build();
    let err = be.start(&spec("A", &[]), gen(1), swallow()).await;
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
    let err = be.start(&spec("A", &[]), gen(1), swallow()).await;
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
    be.start(&spec("A", &[]), gen(1), swallow()).await.expect("up");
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
    be.start(&spec("P", &[0]), gen(1), swallow()).await.expect("up");
    let outcome = be.park(park_yes()).await.expect("parked");
    match outcome {
        flowtilla_engine::backend::ParkOutcome::Parked(parked) => {
            assert_eq!(parked.ram_mib, Some(16));
            assert_eq!(parked.footprint_mib, vec![(0, 7)]);
        }
        other @ (flowtilla_engine::backend::ParkOutcome::Slept
        | flowtilla_engine::backend::ParkOutcome::Refused
        | flowtilla_engine::backend::ParkOutcome::Busy) => {
            panic!("expected Parked, got {other:?}")
        }
    }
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

/// Python: `ProcessEngine.sleep` L793-800 (`serve/engine/process.py`): the
/// RAM check runs after the cache is down; on refusal the VRAM goes back and
/// the engine is as it was.
#[tokio::test]
async fn park_refused_by_the_ram_check_leaves_it_up() {
    let be = FakeBackend::builder("P").can_park(true).ram_mib(16).build();
    be.start(&spec("P", &[0]), gen(1), swallow()).await.expect("up");
    let outcome = be.park(park_no()).await.expect("answered");
    assert_eq!(outcome, flowtilla_engine::backend::ParkOutcome::Refused);
    assert!(!be.is_parked());
    assert!(be.is_up());
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "P".to_string()),
            ("park-refused".to_string(), "P".to_string()),
        ]
    );
}

/// Python: adapted: `Service.sleep` answering that the RAM would not fit
/// (`serve/service.py`, `SLEEP_RAM_MARGIN_MIB`): an idle sleep refuses too.
#[tokio::test]
async fn sleep_refuses_without_ram() {
    let be = FakeBackend::builder("S").can_sleep(true).build();
    be.start(&spec("S", &[]), gen(1), swallow()).await.expect("up");
    let outcome = be.sleep(park_no()).await.expect("answered");
    assert_eq!(outcome, flowtilla_engine::backend::ParkOutcome::Refused);
    assert!(!be.is_asleep());
    assert_eq!(
        be.log().tuples(),
        vec![
            ("start".to_string(), "S".to_string()),
            ("park-refused".to_string(), "S".to_string()),
        ]
    );
}

/// Python: adapted: the unmeasured engine of `serve/tests/test_parking.py`
/// (`test_parking.py:113` family): held RAM `None` -> nothing is guessed.
#[tokio::test]
async fn unmeasured_park_holds_no_ram_number() {
    let be = FakeBackend::builder("U").can_park(true).ram_mib(None).build();
    be.start(&spec("U", &[]), gen(1), swallow()).await.expect("up");
    let outcome = be.park(park_yes()).await.expect("parked");
    match outcome {
        flowtilla_engine::backend::ParkOutcome::Parked(parked) => assert_eq!(parked.ram_mib, None),
        other @ (flowtilla_engine::backend::ParkOutcome::Slept
        | flowtilla_engine::backend::ParkOutcome::Refused
        | flowtilla_engine::backend::ParkOutcome::Busy) => {
            panic!("expected Parked, got {other:?}")
        }
    }
}

/// Python: `Service._wake_vram_check` (`serve/service.py` L814-832): the wake
/// check names every card that is short, with its figures and the holders;
/// the engine stays asleep.
#[tokio::test]
async fn blocked_wake_lists_every_short_card() {
    let be = FakeBackend::builder("W")
        .can_park(true)
        .footprint(vec![(0, 8000), (1, 4000)])
        .wake_blocked(true)
        .build();
    be.start(&spec("W", &[0, 1]), gen(1), swallow()).await.expect("up");
    be.park(park_yes()).await.expect("parked");
    let err = be.wake(&[(0, 100), (1, 50)]).await.expect_err("blocked");
    let EngineError::WakeBlocked { short } = &err else {
        panic!("expected WakeBlocked, got {err:?}");
    };
    assert_eq!(short.len(), 2);
    assert_eq!(short[0].card, 0);
    assert_eq!(short[0].need_mib, 8000);
    assert_eq!(short[0].free_mib, 100);
    assert_eq!(short[1].card, 1);
    assert_eq!(short[1].free_mib, 50);
    let text = err.to_string();
    assert!(text.contains("GPU 0 needs 8000 MiB and has 100 MiB free"), "{text}");
    assert!(text.contains("GPU 1 needs 4000 MiB and has 50 MiB free"), "{text}");
    assert!(text.contains("the model stays asleep until that is free"), "{text}");
    assert!(text.contains("held by another program"), "{text}");
    assert!(be.is_parked());
    be.release_wake();
    be.wake(&[(0, 100), (1, 50)]).await.expect("now ok");
    assert!(!be.is_parked());
}

/// Python: `vram_check(parked)` checks each parked card; a card with more
/// free than the state needs is not short.
#[tokio::test]
async fn wake_with_enough_on_every_card_succeeds() {
    let be = FakeBackend::builder("W")
        .can_park(true)
        .footprint(vec![(0, 100), (1, 50)])
        .wake_blocked(true)
        .build();
    be.start(&spec("W", &[0, 1]), gen(1), swallow()).await.expect("up");
    be.park(park_yes()).await.expect("parked");
    be.release_wake();
    be.wake(&[(0, 100), (1, 50)]).await.expect("exactly enough wakes");
    assert!(!be.is_parked());
}

/// Python: adapted: `ParkedEngine.discard` of `serve/tests/test_router.py`:
/// the evict is recorded, then the engine is ended.
#[tokio::test]
async fn evict_ends_a_parked_replica() {
    let be = FakeBackend::builder("E").can_park(true).build();
    be.start(&spec("E", &[0]), gen(1), swallow()).await.expect("up");
    be.park(park_yes()).await.expect("parked");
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
    be.start(&spec("E", &[0]), gen(1), swallow()).await.expect("up");
    be.park(park_yes()).await.expect("parked");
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
    be.start(&spec("A", &[]), gen(1), swallow()).await.expect("up");
    let err = be.sleep(park_yes()).await.expect_err("no sleep");
    assert!(matches!(err, EngineError::Unsupported("sleep")));
    assert!(err.to_string().contains("unsupported"));
    let err = be.park(park_yes()).await.expect_err("no park");
    assert!(matches!(err, EngineError::Unsupported("park")));
}

/// Python: adapted: `SleepyEngine` of `serve/tests/test_sleep.py` and
/// `ControlledEngine` of `serve/tests/test_sleep_control.py`: sleeping and
/// waking count, the engine stays up asleep.
#[tokio::test]
async fn sleep_and_wake_from_sleep() {
    let be = FakeBackend::builder("S").can_sleep(true).build();
    be.start(&spec("S", &[]), gen(1), swallow()).await.expect("up");
    let outcome = be.sleep(park_yes()).await.expect("asleep");
    assert_eq!(outcome, flowtilla_engine::backend::ParkOutcome::Slept);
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
    be.start(&spec("C", &[]), gen(1), swallow()).await.expect("up");
    be.sleep(park_yes()).await.expect("asleep");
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
        .capabilities(
            Capabilities::new()
                .with_can_unload(true)
                .with_can_sleep(true)
                .with_vision(true)
                .with_memory_model(flowtilla_engine::capabilities::MemoryModel::MappedWeights)
                .with_multi_card(vec![flowtilla_engine::capabilities::GpuMode::Tensor]),
        )
        .build();
    let ready = be.start(&spec("A", &[]), gen(1), swallow()).await.expect("up");
    assert_eq!(ready.slots, 4);
    assert_eq!(ready.max_context, 32_768);
    assert_eq!(ready.info.get("eos_ids").map(String::as_str), Some("0,1"));
    assert_eq!(be.weights_bytes(), Some(1234));
    assert_eq!(be.launch_fingerprint(), "fp-1");
    assert_eq!(be.death_note().as_deref(), Some("the engine was killed by signal 11"));
    assert!(be.capabilities().vision);
    assert_eq!(
        be.capabilities().multi_card,
        vec![flowtilla_engine::capabilities::GpuMode::Tensor]
    );
}

/// Python: adapted: `ProcessEngine.restart` reporting a new pid per spawn; the
/// pids differ across fakes of one test (`SwapEngine` instances sharing `log`).
#[tokio::test]
async fn pids_differ_across_fakes_and_spawns() {
    let log = flowtilla_engine::fake_api::FakeLog::new();
    let a = FakeBackend::builder("A").log(Arc::clone(&log)).build();
    let b = FakeBackend::builder("B").log(Arc::clone(&log)).build();
    let seen = Arc::new(Mutex::new(Vec::new()));
    for be in [&a, &b, &a] {
        let sink = Arc::clone(&seen);
        let s = be
            .start(
                &spec("x", &[]),
                gen(5),
                Box::new(move |sp| sink.lock().unwrap().push(sp)),
            )
            .await;
        s.expect("up");
    }
    let seen = seen.lock().unwrap();
    assert_ne!(seen[0].pids[0], seen[1].pids[0]);
    assert_ne!(seen[0].pids[0], seen[2].pids[0]);
    assert_eq!(seen[0].generation, gen(5));
}

/// Plan §task 4c: the per-card VRAM the loaded engine uses, seen by the
/// router's card checks; nothing when it is down.
#[tokio::test]
async fn vram_used_shows_while_loaded() {
    let be = FakeBackend::builder("A").vram_used(vec![(0, 4000), (1, 3000)]).build();
    assert_eq!(be.vram_used(), [] as [(u32, u64); 0]);
    be.start(&spec("A", &[0, 1]), gen(1), swallow()).await.expect("up");
    assert_eq!(be.vram_used(), vec![(0, 4000), (1, 3000)]);
    be.unload().await.expect("down");
    assert_eq!(be.vram_used(), [] as [(u32, u64); 0]);
}

/// Python: `Service.load_status` / `SwapEngine.load_status = {"percent": 42,
/// "gib": 12.3}` of `serve/tests/test_loading.py`: a test can set and read
/// the load's progress figures.
#[tokio::test]
async fn load_status_is_set_and_read() {
    let mut load = BTreeMap::new();
    load.insert("percent".to_string(), "42".to_string());
    let be = FakeBackend::builder("A").load_status(load).build();
    assert_eq!(be.load_status().get("percent").map(String::as_str), Some("42"));
    let mut more = be.load_status();
    more.insert("gib".to_string(), "12.3".to_string());
    be.set_load_status(more);
    assert_eq!(be.load_status().get("gib").map(String::as_str), Some("12.3"));
}
