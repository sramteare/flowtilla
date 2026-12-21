//! Engine-death lines: an engine that ends on its own is said so at once
//! (beyond Python, which notices only at the next request or load), the
//! next load says why it restarts, and a planned end says nothing.
//!
//! The engine is `flowtilla_engine`'s `FakeBackend` with a death note: a
//! `kill_now` ends its process unasked, so the actor's `exited()` watcher
//! reports `Event::ProcessExited` the way a SIGKILLed engine would, and
//! the note the actor reads is the one the builder was given.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::manual_async_fn,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::BTreeMap;
use std::future::Future;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, Exit, Generation as EngineGeneration, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use flowtilla_engine::capabilities::Capabilities;
use flowtilla_engine::fake::FakeBackend;
use flowtilla_engine::outcome::{EngineError, EngineResult};

use flowtilla_router::actor::{Hooks, KillHook, ReplicaBackend, Router};
use flowtilla_router::bounds::OP_DEADLINE;
use flowtilla_router::core::state::{Config, Core};
use flowtilla_router::core::types::{
    Effect, Event, Load, ModelId, OpId, OpKind, OpResult, Outcome, ReplicaId, ReplicaState, Reply,
};
use flowtilla_router::driver::Driver;

mod common;

use common::{cold_replica, drive, registered_model, settle};

/// The note every death in this file reads: an OOM kill, as the live
/// DeepSeek engine's was.
const NOTE: &str = "the engine was killed by SIGKILL, last log line: basalt: out of memory";

/// A `tracing_subscriber::fmt` writer that forwards every slice over a sync
/// channel, so a test reads the actor's lines back (the `swap_log.rs`
/// pattern).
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

/// The capture subscriber installed as this thread's default, and the
/// accumulating reader that reads the lines back. The guard must outlive
/// the test.
fn capture() -> (tracing::subscriber::DefaultGuard, Captured) {
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4096);
    let subscriber = tracing_subscriber::fmt()
        .json()
        .with_ansi(false)
        .with_writer(Capture(tx))
        .finish();
    let guard = tracing::subscriber::set_default(subscriber);
    (
        guard,
        Captured {
            rx,
            text: String::new(),
        },
    )
}

/// The lines captured so far, accumulated: each read drains the channel
/// into the held text, so a wait that polls never loses a line.
struct Captured {
    rx: std::sync::mpsc::Receiver<Vec<u8>>,
    text: String,
}

impl Captured {
    /// Everything captured so far, as text.
    fn text(&mut self) -> String {
        while let Ok(buf) = self.rx.try_recv() {
            self.text.push_str(&String::from_utf8_lossy(&buf));
        }
        self.text.clone()
    }
}

/// Wait, on the paused clock, until `needle` appears in the captured
/// lines: the `exited()` watcher polls on a 10 ms timeout, so the actor
/// needs a few virtual passes, never a real wait.
async fn wait_for(captured: &mut Captured, needle: &str) {
    for _ in 0..200 {
        if captured.text().contains(needle) {
            return;
        }
        tokio::time::advance(Duration::from_millis(20)).await;
        drive().await;
    }
    panic!("the captured lines never carried {needle:?}: {}", captured.text());
}

/// The captured messages, in order, each as its JSON `fields.message`.
fn messages(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| serde_json::from_str::<serde_json::Value>(line).ok())
        .filter_map(|event| event["fields"]["message"].as_str().map(str::to_string))
        .collect()
}

/// A core with one cold model named `A`.
fn cold_model(core: &mut Core) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let replica = cold_replica(core, model, None);
    registered_model(core, "A", model, vec![replica], Vec::new());
    (model, replica)
}

/// One backend map, over the one engine.
fn one_backend(replica: ReplicaId, engine: Arc<FakeBackend>) -> BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> {
    BTreeMap::from([(replica, engine as Arc<dyn ReplicaBackend>)])
}

/// An engine with the death note, ready to be killed unasked.
fn dying_engine() -> Arc<FakeBackend> {
    Arc::new(FakeBackend::builder("A").death_note(NOTE).build())
}

/// (a) An unexpected exit of a resident engine logs the immediate line
/// once, with the model name and the note.
#[tokio::test(start_paused = true)]
async fn an_unexpected_exit_logs_the_immediate_line_once() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = dying_engine();
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    let reply = settle(waiter).await.expect("the load is answered");
    assert!(
        matches!(reply, Reply::Turn { .. }),
        "the load answered with a turn: {reply:?}"
    );

    engine.kill_now();
    wait_for(&mut rx, "its engine ended").await;
    drive().await;
    tokio::time::advance(Duration::from_millis(50)).await;
    drive().await;

    let lines: Vec<String> = messages(&rx.text())
        .into_iter()
        .filter(|line| line.contains("its engine ended"))
        .collect();
    assert_eq!(
        lines,
        vec![format!(
            "[server] warning: A: its engine ended: {NOTE} (the next request restarts it)"
        )],
        "one immediate line, with the model name and the note"
    );
    handle.stop().await.expect("the actor stops");
}

/// (b) The next load after a death logs the restart line with the note
/// before the load's start, and the reload follows at once.
#[tokio::test(start_paused = true)]
async fn the_next_load_logs_the_restart_line_before_starting() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = dying_engine();
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    settle(waiter).await.expect("the first load is answered");

    engine.kill_now();
    wait_for(&mut rx, "its engine ended").await;

    // No extra wait: the load is asked for and answered on the next pass.
    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the reload is accepted");
    drive().await;
    let reply = settle(waiter).await.expect("the reload is answered");
    assert!(
        matches!(reply, Reply::Turn { .. }),
        "the reload answered with a turn: {reply:?}"
    );

    let all = messages(&rx.text());
    let starts: Vec<usize> = all
        .iter()
        .enumerate()
        .filter(|(_, line)| line.starts_with("swap start: load"))
        .map(|(index, _)| index)
        .collect();
    assert_eq!(starts.len(), 2, "two loads, two starts: {all:?}");
    let restarts: Vec<usize> = all
        .iter()
        .enumerate()
        .filter(|(_, line)| line.contains("restarting it"))
        .map(|(index, _)| index)
        .collect();
    assert_eq!(restarts.len(), 1, "one restart line: {all:?}");
    assert!(
        restarts[0] < starts[1],
        "the restart line precedes the reload's start: {all:?}"
    );
    assert_eq!(
        all[restarts[0]],
        format!("[server] warning: {NOTE}, restarting it"),
        "the restart line is exact, with the note and no log path"
    );
    handle.stop().await.expect("the actor stops");
}

/// (c) A planned unload logs no death line, and neither does the load
/// after it - even though the fake's death note would answer.
#[tokio::test(start_paused = true)]
async fn a_planned_unload_logs_no_death_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = dying_engine();
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    settle(waiter).await.expect("the load is answered");

    let waiter = handle.unload(model, None, None, None).expect("the unload is accepted");
    drive().await;
    let reply = settle(waiter).await.expect("the unload is answered");
    assert!(
        matches!(reply, Reply::Unloaded { .. }),
        "the unload answered: {reply:?}"
    );
    // Let the exit report land wherever it lands: the unload asked for it.
    tokio::time::advance(Duration::from_millis(50)).await;
    drive().await;

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the reload is accepted");
    drive().await;
    settle(waiter).await.expect("the reload is answered");

    let text = rx.text();
    assert!(!text.contains("its engine ended"), "no immediate line: {text}");
    assert!(!text.contains("restarting it"), "no restart line: {text}");
    handle.stop().await.expect("the actor stops");
}

/// (c) A router stop ends the engine on the shutdown's word and logs no
/// death line.
#[tokio::test(start_paused = true)]
async fn a_router_stop_logs_no_death_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = dying_engine();
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    settle(waiter).await.expect("the load is answered");

    handle.stop().await.expect("the actor stops");
    let text = rx.text();
    assert!(!text.contains("its engine ended"), "no immediate line: {text}");
    assert!(!text.contains("restarting it"), "no restart line: {text}");
}

/// (c) A re-place grow ends the engine on the router's word: no death
/// line for the planned unload, and no restart line for the reload.
/// X stands on card 0, M on the fallback `[1]` because `[0, 1]` clashes
/// with X; once X unloads, M moves to its preferred `[0, 1]` after the
/// grace, ending and reloading its engine.
#[tokio::test(start_paused = true)]
async fn a_replace_grow_logs_no_death_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config {
        co_resident: true,
        replace_grace: Some(Duration::from_secs(60)),
        ..Config::default()
    });
    // X on card 0 alone; M split over `[0, 1]` (group 0) and `[1]` (group 1).
    let x_model = core.next_model();
    let x_replica = cold_replica(&mut core, x_model, Some(std::collections::BTreeSet::from([0_u32])));
    registered_model(&mut core, "X", x_model, vec![x_replica], Vec::new());
    let m_model = core.next_model();
    let m_replica = cold_replica(&mut core, m_model, None);
    let mut m_placements = Vec::new();
    for set in [&[0_u32, 1][..], &[1_u32][..]] {
        let placement = core.next_placement();
        core.placements.insert(
            placement,
            flowtilla_router::core::state::Placement {
                group: m_placements.len(),
                cards: Some(set.iter().copied().collect()),
                gpu_mode: None,
            },
        );
        m_placements.push(placement);
    }
    registered_model(&mut core, "M", m_model, vec![m_replica], m_placements.clone());
    // One shared log: the pids come from one counter, so the two engines
    // never claim the same pid.
    let shared_log = flowtilla_engine::fake_api::FakeLog::new();
    let mut backends = BTreeMap::new();
    backends.insert(
        x_replica,
        Arc::new(
            FakeBackend::builder("X")
                .death_note(NOTE)
                .log(Arc::clone(&shared_log))
                .build(),
        ) as Arc<dyn ReplicaBackend>,
    );
    backends.insert(
        m_replica,
        Arc::new(FakeBackend::builder("M").death_note(NOTE).log(shared_log).build()) as Arc<dyn ReplicaBackend>,
    );
    let handle = Router::spawn(core, backends, None, Hooks::logging());

    for model in [x_model, m_model] {
        let turn = handle.ids().next_turn();
        let waiter = handle.load(turn, model).expect("the load is accepted");
        drive().await;
        settle(waiter).await.expect("the load is answered");
    }
    let waiter = handle
        .unload(x_model, None, None, None)
        .expect("the unload is accepted");
    drive().await;
    settle(waiter).await.expect("the unload is answered");

    tokio::time::advance(Duration::from_secs(61)).await;
    for _ in 0..200 {
        let starts = rx.text().matches("swap start:").count();
        if starts >= 5 {
            break;
        }
        tokio::time::advance(Duration::from_millis(20)).await;
        drive().await;
    }
    let stopped = handle.stop().await.expect("the actor stops");
    let text = rx.text();
    assert_eq!(
        text.matches("swap start:").count(),
        5,
        "X load, M load, X unload, M unload, M reload: {text}"
    );
    assert!(!text.contains("its engine ended"), "no immediate line: {text}");
    assert!(!text.contains("restarting it"), "no restart line: {text}");
    assert!(stopped.residents.contains(&m_model), "M is resident again");
    assert_eq!(
        stopped.models.get(&m_model).and_then(|entry| entry.active),
        Some(m_placements[0]),
        "the grow landed M on its preferred placement"
    );
}

/// A `FakeBackend` whose log path is known: the lifecycle rides the fake,
/// `log_path` answers the path.
struct LoggedEngine {
    inner: Arc<FakeBackend>,
    log_path: PathBuf,
}

impl Backend for LoggedEngine {
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.inner.start(spec, generation, on_spawn)
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        self.inner.death_note()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }

    fn log_path(&self) -> Option<PathBuf> {
        Some(self.log_path.clone())
    }
}

/// (e) A backend that reports a log path: the immediate line ends with
/// `, log {path})` inside the parentheses, and the restart line names the
/// path after a comma.
#[tokio::test(start_paused = true)]
async fn a_known_log_path_names_it_in_the_death_lines() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let inner = dying_engine();
    let path = PathBuf::from("/logs/A.log");
    let engine = Arc::new(LoggedEngine {
        inner: Arc::clone(&inner),
        log_path: path.clone(),
    });
    let handle = Router::spawn(
        core,
        BTreeMap::from([(replica, engine as Arc<dyn ReplicaBackend>)]),
        None,
        Hooks::logging(),
    );

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    settle(waiter).await.expect("the load is answered");

    inner.kill_now();
    wait_for(&mut rx, "its engine ended").await;

    let lines: Vec<String> = messages(&rx.text())
        .into_iter()
        .filter(|line| line.contains("its engine ended"))
        .collect();
    assert_eq!(
        lines,
        vec![format!(
            "[server] warning: A: its engine ended: {NOTE} (the next request restarts it, log {})",
            path.display()
        )],
        "the immediate line names the log path"
    );

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the reload is accepted");
    drive().await;
    settle(waiter).await.expect("the reload is answered");

    let restarts: Vec<String> = messages(&rx.text())
        .into_iter()
        .filter(|line| line.contains("restarting it"))
        .collect();
    assert_eq!(
        restarts,
        vec![format!(
            "[server] warning: {NOTE}, restarting it, log {}",
            path.display()
        )],
        "the restart line names the log path"
    );
    handle.stop().await.expect("the actor stops");
}

/// (f) An unload that fails leaves the engine running, so its later death
/// by itself is unasked: the immediate line IS logged.
#[tokio::test(start_paused = true)]
async fn a_failed_unload_then_a_death_still_logs_the_immediate_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = Arc::new(FakeBackend::builder("A").death_note(NOTE).unload_stuck().build());
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    settle(waiter).await.expect("the load is answered");

    let waiter = handle.unload(model, None, None, None).expect("the unload is accepted");
    drive().await;
    // A failed ending is not answered with `Unloaded`: the waiter closes.
    let _ = settle(waiter).await;
    drive().await;

    engine.kill_now();
    wait_for(&mut rx, "its engine ended").await;

    let lines: Vec<String> = messages(&rx.text())
        .into_iter()
        .filter(|line| line.contains("its engine ended"))
        .collect();
    assert_eq!(
        lines,
        vec![format!(
            "[server] warning: A: its engine ended: {NOTE} (the next request restarts it)"
        )],
        "the death after a failed unload is logged, not silenced"
    );
    handle.stop().await.expect("the actor stops");
}

/// A kill seam that ends the fake the way a real kill ends a process, and
/// counts the kills, so a test can tell the router asked for one.
struct KillEngine {
    engine: Arc<FakeBackend>,
    count: AtomicUsize,
}

impl KillHook for KillEngine {
    fn kill(&self, _pid: u32) {
        self.count.fetch_add(1, Ordering::SeqCst);
        self.engine.kill_now();
    }
}

/// The pid the hanging start reports.
const HANG_PID: u32 = 4711;

/// The shared flags of [`HangThenOk`]: its first start spawns and then hangs
/// until released, and its `exited` resolves once the test (or a kill) says
/// the process is gone.
struct HangShared {
    generation: AtomicU64,
    calls: AtomicUsize,
    exit_flag: AtomicBool,
    release_flag: AtomicBool,
    exit_notify: tokio::sync::Notify,
    release_notify: tokio::sync::Notify,
}

/// An engine whose first start spawns, then hangs until released (returning
/// a died error, so the load retries on the fake), and whose later starts
/// ride the fake. Its `exited` resolves only on a kill, not on the fake's
/// own state, so a test controls exactly when the exit lands.
struct HangThenOk {
    inner: Arc<FakeBackend>,
    shared: Arc<HangShared>,
}

impl Backend for HangThenOk {
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: EngineGeneration,
        mut on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        let inner = Arc::clone(&self.inner);
        let shared = Arc::clone(&self.shared);
        async move {
            if shared.calls.fetch_add(1, Ordering::SeqCst) == 0 {
                shared.generation.store(generation.0, Ordering::SeqCst);
                on_spawn(Spawned {
                    pids: vec![HANG_PID],
                    generation,
                });
                loop {
                    if shared.release_flag.load(Ordering::SeqCst) {
                        return Err(EngineError::Died { note: NOTE.to_string() });
                    }
                    let _ = tokio::time::timeout(Duration::from_millis(10), shared.release_notify.notified()).await;
                }
            }
            inner.start(spec, generation, on_spawn).await
        }
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        let shared = Arc::clone(&self.shared);
        async move {
            loop {
                if shared.exit_flag.swap(false, Ordering::SeqCst) {
                    return Exit {
                        pid: HANG_PID,
                        generation: EngineGeneration(shared.generation.load(Ordering::SeqCst)),
                        note: NOTE.to_string(),
                    };
                }
                let _ = tokio::time::timeout(Duration::from_millis(10), shared.exit_notify.notified()).await;
            }
        }
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        self.inner.death_note()
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }
}

/// A kill seam that ends a [`HangThenOk`] the way a real kill ends a
/// process, and counts the kills.
struct KillHang {
    shared: Arc<HangShared>,
    count: AtomicUsize,
}

impl KillHook for KillHang {
    fn kill(&self, _pid: u32) {
        self.count.fetch_add(1, Ordering::SeqCst);
        self.shared.exit_flag.store(true, Ordering::SeqCst);
        self.shared.exit_notify.notify_waiters();
    }
}

fn hang_engine() -> Arc<HangThenOk> {
    Arc::new(HangThenOk {
        inner: dying_engine(),
        shared: Arc::new(HangShared {
            generation: AtomicU64::new(0),
            calls: AtomicUsize::new(0),
            exit_flag: AtomicBool::new(false),
            release_flag: AtomicBool::new(false),
            exit_notify: tokio::sync::Notify::new(),
            release_notify: tokio::sync::Notify::new(),
        }),
    })
}

/// (d) A first load, which never ran, logs no restart line.
#[tokio::test(start_paused = true)]
async fn a_first_load_logs_no_restart_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = dying_engine();
    let handle = Router::spawn(core, one_backend(replica, engine), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    settle(waiter).await.expect("the load is answered");

    let text = rx.text();
    assert!(!text.contains("its engine ended"), "no immediate line: {text}");
    assert!(!text.contains("restarting it"), "no restart line: {text}");
    handle.stop().await.expect("the actor stops");
}

/// (g) A failed load whose engine the router kills in `end_placement`
/// cleanup logs no death line, and the next load logs no restart line: the
/// kill was the router's own.
#[tokio::test(start_paused = true)]
async fn a_failed_load_killed_by_the_router_logs_no_death_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = Arc::new(
        FakeBackend::builder("A")
            .death_note(NOTE)
            .fail_start_after_spawn("the weights are corrupt")
            .build(),
    );
    let kill = Arc::new(KillEngine {
        engine: Arc::clone(&engine),
        count: AtomicUsize::new(0),
    });
    let hooks = Hooks {
        kill: kill.clone(),
        persist: Hooks::logging().persist,
        accounting: Hooks::logging().accounting,
    };
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, hooks);

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    let reply = settle(waiter).await.expect("the failed load is answered");
    assert!(
        !matches!(reply, Reply::Turn { .. }),
        "the failed load does not answer with a turn: {reply:?}"
    );
    // Let the cleanup kill and its exit report land.
    tokio::time::advance(Duration::from_millis(50)).await;
    drive().await;
    assert!(
        kill.count.load(Ordering::SeqCst) >= 1,
        "the router killed the failed load's engine"
    );

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the reload is accepted");
    drive().await;
    let reply = settle(waiter).await.expect("the reload is answered");
    assert!(!matches!(reply, Reply::Turn { .. }), "the reload also fails: {reply:?}");
    tokio::time::advance(Duration::from_millis(50)).await;
    drive().await;

    let text = rx.text();
    assert!(!text.contains("its engine ended"), "no immediate line: {text}");
    assert!(!text.contains("restarting it"), "no restart line: {text}");
    handle.stop().await.expect("the actor stops");
}

/// (h) The deadline sweep's kill of an op that overran logs no death line:
/// the kill was the router's own.
#[tokio::test(start_paused = true)]
async fn a_deadline_sweep_kill_logs_no_death_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = hang_engine();
    let kill = Arc::new(KillHang {
        shared: Arc::clone(&engine.shared),
        count: AtomicUsize::new(0),
    });
    let hooks = Hooks {
        kill: kill.clone(),
        persist: Hooks::logging().persist,
        accounting: Hooks::logging().accounting,
    };
    let handle = Router::spawn(
        core,
        BTreeMap::from([(replica, engine as Arc<dyn ReplicaBackend>)]),
        None,
        hooks,
    );

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;

    tokio::time::advance(OP_DEADLINE + Duration::from_secs(1)).await;
    for _ in 0..100 {
        if kill.count.load(Ordering::SeqCst) >= 1 {
            break;
        }
        tokio::time::advance(Duration::from_millis(20)).await;
        drive().await;
    }
    // Let the kill's exit report land.
    tokio::time::advance(Duration::from_millis(50)).await;
    drive().await;
    assert!(
        kill.count.load(Ordering::SeqCst) >= 1,
        "the sweep killed the overran op's engine"
    );
    let _ = settle(waiter).await;

    let text = rx.text();
    assert!(!text.contains("its engine ended"), "no immediate line: {text}");
    assert!(!text.contains("restarting it"), "no restart line: {text}");
    handle.stop().await.expect("the actor stops");
}

/// (i) An engine that dies while `Loading` (never ready) logs no immediate
/// line and no restart line: the death was the load's own failure, and the
/// only line it says is the failed load's `[server] error: ... did not
/// load: ...` line, carrying the death note once.
#[tokio::test(start_paused = true)]
async fn a_death_while_loading_logs_only_the_did_not_load_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = Arc::new(
        FakeBackend::builder("A")
            .death_note(NOTE)
            .fail_start_after_spawn("the weights are corrupt")
            .build(),
    );
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, Hooks::logging());

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    let reply = settle(waiter).await.expect("the failed load is answered");
    assert!(
        !matches!(reply, Reply::Turn { .. }),
        "the failed load does not answer with a turn: {reply:?}"
    );
    tokio::time::advance(Duration::from_millis(50)).await;
    drive().await;

    let lines: Vec<String> = messages(&rx.text())
        .into_iter()
        .filter(|line| line.contains("[server] error:"))
        .collect();
    assert_eq!(
        lines,
        vec![format!(
            "router: [server] error: A did not load: the weights are corrupt: {NOTE}"
        )],
        "exactly one did-not-load line, with the death note"
    );
    let text = rx.text();
    assert!(!text.contains("its engine ended"), "no immediate line: {text}");
    assert!(!text.contains("restarting it"), "no restart line: {text}");
    handle.stop().await.expect("the actor stops");
}

/// An engine whose start times out, with no death note: the load fails
/// without the engine dying.
struct TimedOutEngine {
    inner: Arc<FakeBackend>,
}

impl Backend for TimedOutEngine {
    fn start(
        &self,
        _spec: &LaunchSpec,
        _generation: EngineGeneration,
        _on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        async {
            Err(EngineError::TimedOut {
                op: "start",
                after_s: 30,
            })
        }
    }

    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.unload()
    }

    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.park(fits)
    }

    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake(free_mib)
    }

    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.evict()
    }

    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.inner.sleep(fits)
    }

    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.inner.wake_from_sleep()
    }

    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.inner.exited()
    }

    fn capabilities(&self) -> Capabilities {
        self.inner.capabilities()
    }

    fn death_note(&self) -> Option<String> {
        None
    }

    fn weights_bytes(&self) -> Option<u64> {
        self.inner.weights_bytes()
    }

    fn launch_fingerprint(&self) -> String {
        self.inner.launch_fingerprint()
    }
}

/// A load that fails without the engine dying logs exactly one
/// `[server] error: ... did not load: ...` line with its own error and no
/// death note.
#[tokio::test(start_paused = true)]
async fn a_load_that_fails_without_a_death_logs_only_its_own_error() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = Arc::new(TimedOutEngine {
        inner: Arc::new(FakeBackend::builder("A").build()),
    });
    let handle = Router::spawn(
        core,
        BTreeMap::from([(replica, engine as Arc<dyn ReplicaBackend>)]),
        None,
        Hooks::logging(),
    );

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    let reply = settle(waiter).await.expect("the failed load is answered");
    assert!(
        !matches!(reply, Reply::Turn { .. }),
        "the failed load does not answer with a turn: {reply:?}"
    );
    tokio::time::advance(Duration::from_millis(50)).await;
    drive().await;

    let lines: Vec<String> = messages(&rx.text())
        .into_iter()
        .filter(|line| line.contains("[server] error:"))
        .collect();
    assert_eq!(
        lines,
        vec!["router: [server] error: A did not load: the engine did not finish start within 30 s".to_string()],
        "exactly one did-not-load line, with its own error and no death note"
    );
    assert!(!rx.text().contains(NOTE), "no death note in the line");
    handle.stop().await.expect("the actor stops");
}

/// Two requests waiting on the same failed load still log only one
/// `[server] error: ... did not load: ...` line.
#[tokio::test(start_paused = true)]
async fn two_requests_waiting_on_one_failed_load_log_one_did_not_load_line() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = Arc::new(
        FakeBackend::builder("A")
            .death_note(NOTE)
            .fail_start_after_spawn("the weights are corrupt")
            .build(),
    );
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, Hooks::logging());

    let first = handle
        .join(handle.ids().next_turn(), model, true, false, None, String::new())
        .expect("the first request is accepted");
    let second = handle
        .join(handle.ids().next_turn(), model, true, false, None, String::new())
        .expect("the second request is accepted");
    drive().await;
    for waiter in [first, second] {
        let reply = settle(waiter).await.expect("the waiting request is answered");
        assert!(
            matches!(reply, Reply::Failed { .. }),
            "the waiting request fails with the load: {reply:?}"
        );
    }
    tokio::time::advance(Duration::from_millis(50)).await;
    drive().await;

    let lines: Vec<String> = messages(&rx.text())
        .into_iter()
        .filter(|line| line.contains("[server] error:"))
        .collect();
    assert_eq!(
        lines,
        vec![format!(
            "router: [server] error: A did not load: the weights are corrupt: {NOTE}"
        )],
        "one did-not-load line for two waiting requests"
    );
    handle.stop().await.expect("the actor stops");
}

/// (j) An unload answered `NotLoaded` leaves no planned-end mark behind: a
/// later real death of a new generation is still logged.
#[tokio::test(start_paused = true)]
async fn an_unload_answered_not_loaded_leaves_a_later_death_loggable() {
    let (_guard, mut rx) = capture();
    let mut core = Core::new(Config::default());
    let (model, replica) = cold_model(&mut core);
    let engine = dying_engine();
    let handle = Router::spawn(core, one_backend(replica, Arc::clone(&engine)), None, Hooks::logging());

    let waiter = handle.unload(model, None, None, None).expect("the unload is accepted");
    drive().await;
    let reply = settle(waiter).await.expect("the unload is answered");
    assert!(
        matches!(
            reply,
            Reply::Unloaded {
                result: OpResult::NotLoaded,
                ..
            }
        ),
        "the unload of a cold model answers NotLoaded: {reply:?}"
    );

    let turn = handle.ids().next_turn();
    let waiter = handle.load(turn, model).expect("the load is accepted");
    drive().await;
    settle(waiter).await.expect("the load is answered");

    engine.kill_now();
    wait_for(&mut rx, "its engine ended").await;

    let lines: Vec<String> = messages(&rx.text())
        .into_iter()
        .filter(|line| line.contains("its engine ended"))
        .collect();
    assert_eq!(
        lines,
        vec![format!(
            "[server] warning: A: its engine ended: {NOTE} (the next request restarts it)"
        )],
        "the later real death is logged, not silenced"
    );
    handle.stop().await.expect("the actor stops");
}

// F9 (`/v1/load`) at Core level: `Event::Load` opens the load with no swap
// under way, so a failed start lands in `schedule::on_op_done`'s F9 arm.

/// A driver with one model that is resident and current but whose engine
/// is cold - the state the placements F9 test drives: `/v1/load` then
/// starts through `load_engine`, with no swap under way, so a failed start
/// lands in F9's arm and not in `fail_head`'s.
fn cold_driver(name: &str) -> (Driver, ModelId, ReplicaId) {
    let mut driver = Driver::new(Config::default());
    let model = driver.core_mut().next_model();
    let replica = cold_replica(driver.core_mut(), model, None);
    registered_model(driver.core_mut(), name, model, vec![replica], Vec::new());
    driver.core_mut().residents.push(model);
    driver.core_mut().current = Some(model);
    (driver, model, replica)
}

/// The last `Load` op an effect list started.
fn last_load_op(effects: &[Effect]) -> OpId {
    effects
        .iter()
        .rev()
        .find_map(|effect| match effect {
            Effect::StartOp {
                op, kind: OpKind::Load, ..
            } => Some(*op),
            Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::Log { .. }
            | Effect::SwapNote(_) => None,
        })
        .expect("a load op was started")
}

/// Bring `model` up to a `Loading` engine through `/v1/load` (F9), reporting
/// its spawn, and return the load op.
fn boot_starting(driver: &mut Driver, model: ModelId, pid: u32) -> OpId {
    let replica = driver
        .core()
        .models
        .get(&model)
        .and_then(|entry| entry.replicas.first().copied())
        .expect("the model has an engine");
    let effects = driver.step(Event::Load(Load {
        turn: driver.core().next_turn(),
        model,
    }));
    let op = last_load_op(&effects);
    let ReplicaState::Loading { generation, .. } = &driver.core().replicas[&replica].state else {
        panic!("the engine is not loading");
    };
    let generation = *generation;
    driver.step(Event::Spawned {
        replica,
        generation,
        pids: vec![pid],
    });
    op
}

/// The `Effect::Log` lines an effect list carries that say `did not load`.
fn did_not_load_lines(effects: &[Effect]) -> Vec<String> {
    effects
        .iter()
        .filter_map(|effect| match effect {
            Effect::Log { line } if line.contains("did not load") => Some(line.clone()),
            Effect::Log { .. }
            | Effect::Reply(_)
            | Effect::StartOp { .. }
            | Effect::Kill { .. }
            | Effect::PersistRamNeeds
            | Effect::ReadRam
            | Effect::PidProbe { .. }
            | Effect::ApplyVramReserve { .. }
            | Effect::RequestAccounted { .. }
            | Effect::TotalsReset { .. }
            | Effect::SwapNote(_) => None,
        })
        .collect()
}

/// A failed `/v1/load` whose engine dies at start logs exactly one
/// `did not load` line, with the death note.
#[test]
fn a_f9_load_whose_engine_dies_at_start_logs_did_not_load_once() {
    let (mut driver, model, _replica) = cold_driver("A");
    let death = || Outcome::EngineDied {
        message: format!("the weights are corrupt: {NOTE}"),
    };
    let op = boot_starting(&mut driver, model, 99);
    // The first death is retried inside `RESTART_TRIES`; the second ends it.
    let retry = driver.complete_op(op, Err(death()));
    let failed = driver.complete_op(last_load_op(&retry), Err(death()));
    assert_eq!(
        did_not_load_lines(&failed),
        vec![format!(
            "[server] error: A did not load: the weights are corrupt: {NOTE}"
        )],
        "exactly one did-not-load line, with the death note: {failed:?}"
    );
    driver.assert_invariants();
}

/// A `/v1/load` refused for RAM logs no `did not load` line from F9.
#[test]
fn a_f9_load_refused_for_ram_logs_no_did_not_load_line() {
    let (mut driver, model, _replica) = cold_driver("A");
    let op = boot_starting(&mut driver, model, 99);
    let failed = driver.complete_op(
        op,
        Err(Outcome::RamShort {
            model: "A".to_string(),
            need_mib: 60_000,
            available_mib: 1_000,
            floor_mib: 3_072,
            wrapped: None,
        }),
    );
    assert_eq!(
        did_not_load_lines(&failed),
        Vec::<String>::new(),
        "a RAM refusal is not a start failure: {failed:?}"
    );
    driver.assert_invariants();
}

/// A `/v1/load` refused for VRAM logs no `did not load` line from F9.
#[test]
fn a_f9_load_refused_for_vram_logs_no_did_not_load_line() {
    let (mut driver, model, _replica) = cold_driver("A");
    let op = boot_starting(&mut driver, model, 99);
    let failed = driver.complete_op(
        op,
        Err(Outcome::GpuBusy {
            message:
                "the GPU is in use by another program: 2000 MiB of VRAM free, the model needs 8000 (min_free_vram_mib)"
                    .to_string(),
            engine_refused: false,
        }),
    );
    assert_eq!(
        did_not_load_lines(&failed),
        Vec::<String>::new(),
        "a VRAM refusal is not a start failure: {failed:?}"
    );
    driver.assert_invariants();
}
