//! The generic adapter's backend: one OpenAI-compatible engine run as a child
//! process, driven through the process supervisor (plan §6 P1) and its own
//! HTTP port (`probe`).
//!
//! One instance is one replica (plan §6 LB4). The state of the child lives in
//! a `tokio::sync::watch` sender: every reader `borrow()`s the value and drops
//! the borrow before any `.await` (the workspace bans `Mutex`/`RwLock`, and a
//! watch borrow held across an await would hold the value's read lock). The
//! child process itself has exactly ONE owner: an actor task that holds the
//! `Supervised` handle, reaps it, and takes stop commands over an `mpsc`, so
//! no two tasks ever signal or reap the same pid.
//!
//! Python: the `ProcessEngine` of `serve/engine/process.py` behind
//! `serve/service.py` — `restart()`, `alive()`, `unload()`, `death_note()` —
//! but driving an HTTP engine's signals and health URL instead of Basalt's
//! stdio protocol (plan §4: "spawn on given cards, wait for a health
//! endpoint").

use std::collections::BTreeMap;
use std::future::Future;
use std::io;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::{mpsc, oneshot, watch};

use flowtilla_config::profile::EngineProfile;

use crate::backend::{
    Backend, Exit, Generation, Health, LaunchSpec, ParkCheck, ParkOutcome, Ready, SpawnReport, Spawned,
};
use crate::capabilities::Capabilities;
use crate::outcome::{EngineError, EngineResult};
use crate::process::exit::ExitSummary;
use crate::process::logs::death_note_of;
use crate::process::port::{is_reserved, pick_port};
use crate::process::spawn::{spawn, SpawnRequest, Stdin, Supervised};
use crate::process::stop::{stop, StopBounds, StopOutcome};
use crate::process::tree::read_tree;

use super::probe;
use super::profile::{launch_cwd, render_argv, render_env};

/// How often the owner task polls its child with [`Supervised::reap`]. A
/// process that died on its own is reported within this interval; the poll is
/// a `try_wait`, so it costs nothing while the child runs.
const REAP_POLL: Duration = Duration::from_millis(100);

/// Slack added to a stop ladder's own bound when waiting for its answer: the
/// ladder bounds the rungs, the slack covers the scheduling of the blocking
/// task that runs it, so no wait here is unbounded.
const STOP_SLACK: Duration = Duration::from_secs(5);

/// The one command the owner task takes for the child it owns.
enum Command {
    /// The readiness loop saw the first `Ready`: publish it into the state.
    Ready {
        /// When the engine first answered ready.
        at: Instant,
    },
    /// End the child through the stop ladder and report how it ended.
    Stop {
        /// Where the outcome goes: `Err` only when the ladder itself failed.
        reply: oneshot::Sender<Result<StopOutcome, String>>,
    },
}

/// The lifecycle state of the child. Readers `borrow()` it and NEVER hold the
/// borrow across an `.await`; the owner task is the only writer.
#[derive(Debug, Clone, PartialEq)]
pub enum RunState {
    /// No process: never started, or a launch that has not spawned one yet.
    Down,
    /// A process exists (ready or still loading): its pid tree, the
    /// generation the router gave this start, the address its HTTP port
    /// listens on, when it first answered ready, and the launch fingerprint.
    Running {
        /// The engine's own pid.
        pid: u32,
        /// The process tree: the engine's pid first, then its children (the
        /// engine's own sidecars), as `Router._own_pids` collects them.
        pids: Vec<u32>,
        /// The never-reused generation this process was started under.
        generation: Generation,
        /// The engine's HTTP address (`127.0.0.1:{port}`).
        addr: SocketAddr,
        /// When this process first answered ready; `None` until it does. The
        /// first `Ready` is the one kept, never refreshed.
        ready_since: Option<Instant>,
        /// The stable launch fingerprint: rendered argv + env + cwd joined.
        fingerprint: String,
    },
    /// The last process ended: its pid, its generation, and the death note.
    Exited(Exit),
}

/// The deadlines [`OpenAiChildBackend`] runs its waits against. Production
/// takes them from [`crate::bounds`]; a test shrinks them through
/// [`OpenAiChildBackend::with_bounds`] so it does not wait 900 s for a
/// readiness timeout.
#[derive(Debug, Clone, Copy)]
pub struct LifeBounds {
    /// How long start waits for the health probe to say ready:
    /// [`crate::bounds::ENGINE_READY_S`].
    pub ready: Duration,
    /// The readiness poll period: [`crate::bounds::HEALTH_POLL_MS`].
    pub poll: Duration,
    /// The bound of one health/slots/metrics/sleep HTTP call:
    /// [`crate::bounds::PROBE_S`].
    pub probe: Duration,
    /// How long an engine that was ready may go without answering ready
    /// before it counts as failed: [`crate::bounds::LOADING_AFTER_READY_S`].
    pub loading_after_ready: Duration,
    /// The stop ladder's rungs: [`StopBounds::from_bounds`].
    pub stop: StopBounds,
}

impl LifeBounds {
    /// The production bounds from [`crate::bounds`].
    #[must_use]
    pub fn production() -> Self {
        Self {
            ready: Duration::from_secs(crate::bounds::ENGINE_READY_S),
            poll: Duration::from_millis(crate::bounds::HEALTH_POLL_MS),
            probe: Duration::from_secs(crate::bounds::PROBE_S),
            loading_after_ready: Duration::from_secs(crate::bounds::LOADING_AFTER_READY_S),
            stop: StopBounds::from_bounds(),
        }
    }
}

/// One replica's OpenAI-compatible child engine: the profile that says how to
/// launch and probe it, the log home, and the watch that carries its state.
///
/// This is LB4 run (a): the process lifecycle. Run (b) adds `generate`, the
/// checkpoint sleep/wake and the `/slots` + `/metrics` reads; until then those
/// trait methods answer [`EngineError::Unsupported`].
pub struct OpenAiChildBackend {
    /// How to launch, probe and stop this engine.
    profile: EngineProfile,
    /// The directory the per-replica log file goes under.
    log_dir: PathBuf,
    /// The replica's name: the log file's stem.
    log_name: String,
    /// The child's lifecycle state; the owner task is the only writer.
    run: watch::Sender<RunState>,
    /// The command channel to the owner task of the current child, `None`
    /// when no child was ever started or the current one was never spawned
    /// through this backend. It lives here (and not in a field a `&self`
    /// method could not set) because [`Backend::start`] takes `&self` and a
    /// watch `send`s through `&self`; the owner holds the receiving half and
    /// ends when this sender goes, which is how a dropped backend stops its
    /// child.
    ctl: watch::Sender<Option<mpsc::Sender<Command>>>,
    /// What the last launch named itself: the fingerprint and the weights
    /// file, kept across the child's end so [`Backend::launch_fingerprint`]
    /// stays stable and [`Backend::weights_bytes`] keeps its answer.
    launch: watch::Sender<Option<Launch>>,
    /// The instant the backend was made, the zero point of `last_ready`.
    born: Instant,
    /// Microseconds since `born` when a health probe last answered ready, 0
    /// when none ever did. A `watch` would need a receiver to be writable and
    /// a plain number needs none: the readiness loop and every `health` stamp
    /// it, and it is read as a copy, so no borrow lives anywhere near an await.
    last_ready: AtomicU64,
    /// The last generation handed to a successful spawn. The router's counter
    /// starts at 1 (`flowtilla-router`'s never-reused counter), so a
    /// generation at or below this one was already used.
    last_generation: AtomicU64,
    /// Bounds a test shrank; `None` runs on the production constants.
    bounds: LifeBounds,
    /// The receiver of `run`, kept so the channel stays writable: a `tokio`
    /// watch fails every `send`, `borrow` and `subscribe` the moment its last
    /// receiver is gone, and this backend is the only reader its channels ever
    /// have. Held, never read — reads go through `run` (`state`, `exited`).
    _run_seen: watch::Receiver<RunState>,
    /// The receiver of `ctl`, held for the same reason as `_run_seen`.
    _ctl_seen: watch::Receiver<Option<mpsc::Sender<Command>>>,
    /// The receiver of `launch`, held for the same reason as `_run_seen`.
    _launch_seen: watch::Receiver<Option<Launch>>,
}

/// What a launch left behind: the fingerprint that identifies it and the
/// weights file it was told to load.
#[derive(Debug, Clone)]
struct Launch {
    /// The rendered argv + env + cwd of the launch.
    fingerprint: String,
    /// The model file the spec named.
    model_path: PathBuf,
}

impl OpenAiChildBackend {
    /// A backend for `profile`, logging to `<log_dir>/<log_name>.log`. It
    /// holds no process until [`Backend::start`] spawns one.
    #[must_use]
    pub fn new(profile: EngineProfile, log_dir: PathBuf, log_name: impl Into<String>) -> Self {
        let (run, keep_run) = watch::channel(RunState::Down);
        let (ctl, keep_ctl) = watch::channel(None);
        let (launch, keep_launch) = watch::channel(None);
        Self {
            profile,
            log_dir,
            log_name: log_name.into(),
            run,
            ctl,
            launch,
            born: Instant::now(),
            last_ready: AtomicU64::new(0),
            last_generation: AtomicU64::new(0),
            bounds: LifeBounds::production(),
            _run_seen: keep_run,
            _ctl_seen: keep_ctl,
            _launch_seen: keep_launch,
        }
    }

    /// A backend whose deadlines are `bounds` instead of the production
    /// constants. For tests: production uses [`OpenAiChildBackend::new`] and
    /// the `crate::bounds` figures.
    #[must_use]
    pub fn with_bounds(mut self, bounds: LifeBounds) -> Self {
        self.bounds = bounds;
        self
    }

    /// The profile this backend launches with.
    #[must_use]
    pub fn profile(&self) -> &EngineProfile {
        &self.profile
    }

    /// The child's log file: `<log_dir>/<log_name>.log`.
    #[must_use]
    pub fn log_path(&self) -> PathBuf {
        self.log_dir.join(format!("{}.log", self.log_name))
    }

    /// A snapshot of the lifecycle state. The borrow is dropped here, so a
    /// caller never holds it across an `.await`.
    fn state(&self) -> RunState {
        self.run.borrow().clone()
    }

    /// Note that the engine answered a ready health probe now.
    fn stamp_ready(&self, at: Instant) {
        let since = at.duration_since(self.born).as_micros();
        self.last_ready
            .store(u64::try_from(since).unwrap_or(u64::MAX), Ordering::SeqCst);
    }

    /// When a health probe last answered ready, `None` when none ever did.
    fn was_ready(&self) -> Option<Instant> {
        match self.last_ready.load(Ordering::SeqCst) {
            0 => None,
            micros => Some(self.born + Duration::from_micros(u64::from(u32::try_from(micros).unwrap_or(u32::MAX)))),
        }
    }

    /// The command sender of the live owner task, when a child is running.
    fn commands(&self) -> Option<mpsc::Sender<Command>> {
        match self.state() {
            RunState::Running { .. } => self.ctl.borrow().clone(),
            RunState::Down | RunState::Exited(_) => None,
        }
    }

    /// The body of [`Backend::start`]: the checks, the spawn, the pid report,
    /// the owner task and the readiness poll.
    async fn start_engine(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> EngineResult<Ready> {
        let bounds = self.bounds;
        if matches!(self.state(), RunState::Running { .. }) {
            return Err(EngineError::Start("already running".to_string()));
        }
        // The generation is the caller's and is never reused: `fetch_max` only
        // ever raises the high-water mark, so a refused start leaves it as it
        // was.
        let previous = self.last_generation.fetch_max(generation.0, Ordering::SeqCst);
        if previous >= generation.0 {
            return Err(EngineError::Start(format!(
                "generation {} was already used",
                generation.0
            )));
        }
        let argv = render_argv(&self.profile, spec).map_err(EngineError::Start)?;
        let env = render_env(&self.profile, spec).map_err(EngineError::Start)?;
        let port = match spec.port {
            Some(port) => {
                if is_reserved(port) {
                    return Err(EngineError::Start(format!(
                        "port {port} is one of the reserved ports {:?}, a child never takes it",
                        crate::process::port::RESERVED_PORTS
                    )));
                }
                port
            }
            None => pick_port().map_err(|e| EngineError::Start(format!("no free port for the engine: {e}")))?,
        };
        // The child is probed on the loopback: the profiles all bind `--host`
        // there (LB1), and `pick_port` binds the same address it hands back.
        let addr = SocketAddr::from(([127, 0, 0, 1], port));
        let cwd = launch_cwd(&self.profile);
        let fingerprint = fingerprint_of(&argv, &env, cwd.as_deref());
        let request = SpawnRequest {
            argv,
            env,
            // EMPTY on purpose: the profile's own `env` carries
            // `CUDA_DEVICE_ORDER`/`CUDA_VISIBLE_DEVICES` (LB1: the CUDA
            // profiles write them so the rendered NVML numbers stay correct),
            // and Maya takes NVML numbers in `--gpus` — mapping the cards into
            // `cuda_order` here would filter the engine twice over.
            cuda_order: Vec::new(),
            log_dir: self.log_dir.clone(),
            log_name: self.log_name.clone(),
            // The generic HTTP child reads no commands on stdin (plan §6 P1).
            stdin: Stdin::Null,
        };
        let log_path = self.log_path();
        // The one step here that carries no deadline: fork/exec of the profile's
        // argv and one `/proc` scan (`read_tree`) wait on no other process, and
        // a timeout could only drop the `Supervised` handle — which would
        // orphan the child it owns. What ends an engine that outlives this task
        // is the parent-death signal the spawn installed (`setpriv --pdeathsig`,
        // plan §6 P1, `process::spawn::NO_PDEATHSIG_WARNING`).
        let (child, pids) = tokio::task::spawn_blocking(move || -> io::Result<(Supervised, Vec<u32>)> {
            let child = spawn(&request)?;
            // The tree: the engine plus the children it forked (an engine's
            // own worker/sidecar processes), so the report covers them and the
            // ladder signals the whole group. A tree that cannot be read
            // reports the engine's own pid alone.
            let pids = read_tree(child.pid()).unwrap_or_else(|_| vec![child.pid()]);
            Ok((child, pids))
        })
        .await
        .map_err(|e| EngineError::Start(format!("the spawn task died: {e}")))?
        .map_err(|e| EngineError::Start(format!("the engine did not start: {e}")))?;
        let pid = child.pid();
        self.launch
            .send(Some(Launch {
                fingerprint: fingerprint.clone(),
                model_path: PathBuf::from(spec.model_path.as_str()),
            }))
            .ok();
        on_spawn(Spawned {
            pids: pids.clone(),
            generation,
        });

        let (tx, rx) = mpsc::channel::<Command>(8);
        self.ctl.send(Some(tx.clone())).ok();
        let owner = Owner {
            child: Some(child),
            pid,
            generation,
            log_path,
            bounds,
            run: self.run.clone(),
        };
        // The state of the new process is published here, while the owner task
        // that reports its death does not exist yet: `Exited` of a *previous*
        // process must not be read as the fate of this one, and the owner never
        // writes `Running`, so the two writers can never lose each other's
        // value.
        self.run
            .send(RunState::Running {
                pid,
                pids: pids.clone(),
                generation,
                addr,
                ready_since: None,
                fingerprint,
            })
            .ok();
        // One owner task per process: it alone holds the `Supervised` handle,
        // so exactly one task reaps and signals this pid tree.
        tokio::spawn(owner.run(rx));

        self.wait_until_ready(addr, &tx).await
    }

    /// Readiness: poll the profile's health endpoint until it says ready, the
    /// child ends, or the startup bound runs out. A start that ends on the
    /// deadline stops the child it spawned: no engine is left running behind a
    /// failed start.
    async fn wait_until_ready(&self, addr: SocketAddr, tx: &mpsc::Sender<Command>) -> EngineResult<Ready> {
        let bounds = self.bounds;
        let deadline = tokio::time::Instant::now() + bounds.ready;
        loop {
            if let RunState::Exited(exit) = self.state() {
                return Err(EngineError::Start(exit.note));
            }
            match probe::health(addr, &self.profile.health, bounds.probe).await {
                Health::Ready => {
                    let at = Instant::now();
                    self.stamp_ready(at);
                    // The owner task stamps the state. `try_send`, so the
                    // ready answer waits on nothing: a publish that does not
                    // land (its queue full, its task gone) leaves the state
                    // `Running` without a ready stamp, and the engine itself
                    // still answers.
                    tx.try_send(Command::Ready { at }).ok();
                    return Ok(Ready {
                        // The slot count and the context size are the engine's
                        // own facts, read from `/slots` by LB4 run (b); until
                        // then this adapter reports the minimum a router needs
                        // to place one request at a time, and no context claim.
                        slots: 1,
                        max_context: 0,
                        info: BTreeMap::new(),
                        capabilities: Some(self.capabilities()),
                    });
                }
                // Every other answer keeps the poll going: a `Loading` is the
                // engine not up yet, and a status the profile maps to
                // `Failed` is still a live child — the startup deadline, not
                // the probe, ends a readiness that never comes.
                Health::Loading | Health::Failed(_) => {}
            }
            if tokio::time::Instant::now() >= deadline {
                let _ = request_stop(tx, bounds.stop).await;
                return Err(EngineError::TimedOut {
                    op: "start",
                    after_s: whole_secs(bounds.ready),
                });
            }
            tokio::time::sleep(bounds.poll).await;
        }
    }

    /// The body of [`Backend::unload`] and [`Backend::evict`]: both end the
    /// process, and the difference between them (giving the GPU state back or
    /// not) only exists for a parked engine, which run (a) never makes.
    ///
    /// A child that was never started, or one that already ended, is a success
    /// for both: nothing is left to release.
    async fn stop_engine(&self) -> EngineResult<()> {
        if !matches!(self.state(), RunState::Running { .. }) {
            return Ok(());
        }
        match self.stop_running().await {
            // Ended on the ladder, or the owner task is gone and stops the
            // child on its way out: nothing this call can still wait for.
            None | Some(Ok(StopOutcome::Exited { .. } | StopOutcome::Killed { .. })) => Ok(()),
            // The ladder itself could not run (a signal refused): the process
            // is still there and owned, which is a start-side failure of the
            // end attempt, named with the ladder's own words.
            Some(Err(note)) => Err(EngineError::Start(note)),
            Some(Ok(StopOutcome::Stuck { pid })) => Err(EngineError::Stuck { pid }),
        }
    }

    /// The body of [`Backend::health`]: the profile's health probe for a live
    /// child, the death note for one that ended, `Failed("not running")` when
    /// no process was ever started.
    ///
    /// `ready_since` in the state is the **first** ready and is never
    /// refreshed; every answer of `Ready` — here and in the startup poll —
    /// stamps `last_ready` instead. A `Loading` after the engine was ready is
    /// only tolerated for [`LifeBounds::loading_after_ready`]: a wedged
    /// `SGLang` answers 503 for ever once its health generation timed out
    /// (`SGLang` @ `30fd0df`, `srt/entrypoints/http_server.py:772-777`), so a
    /// 503 also means wedged and a probe that timed out reads as `Loading`
    /// (`probe::health`) — the deadline is what tells the two apart.
    async fn health_engine(&self) -> EngineResult<Health> {
        let bounds = self.bounds;
        let (addr, ready_since) = match self.state() {
            RunState::Running { addr, ready_since, .. } => (addr, ready_since),
            RunState::Exited(exit) => return Ok(Health::Failed(exit.note)),
            RunState::Down => return Ok(Health::Failed("not running".to_string())),
        };
        match probe::health(addr, &self.profile.health, bounds.probe).await {
            Health::Ready => {
                self.stamp_ready(Instant::now());
                Ok(Health::Ready)
            }
            // A status the profile maps to neither ready nor loading is a
            // broken engine, and the probe already said so.
            Health::Failed(note) => Ok(Health::Failed(note)),
            Health::Loading => {
                let quiet = self.was_ready().or(ready_since).map(|was| was.elapsed());
                if ready_since.is_some() && quiet.is_some_and(|gap| gap > bounds.loading_after_ready) {
                    let gap = quiet.unwrap_or(Duration::ZERO);
                    return Ok(Health::Failed(format!(
                        "not ready for {} s after it was ready",
                        whole_secs(gap)
                    )));
                }
                // Before it was ever ready the startup deadline owns the wait,
                // and that deadline belongs to `start`.
                Ok(Health::Loading)
            }
        }
    }

    /// The body of [`Backend::exited`]: resolves when the state says the
    /// process is gone.
    async fn exited_engine(&self) -> Exit {
        let mut rx = self.run.subscribe();
        if rx.wait_for(|state| matches!(*state, RunState::Exited(_))).await.is_ok() {
            if let RunState::Exited(exit) = rx.borrow_and_update().clone() {
                return exit;
            }
        }
        // The sender is gone (the backend was dropped) or a newer start won the
        // race before this call read the state: report what the state holds.
        // Cloned out first — the borrow must not outlive the local it is read
        // from, and nothing here may hold one across an await.
        let last = rx.borrow_and_update().clone();
        match last {
            RunState::Exited(exit) => exit,
            RunState::Running { pid, generation, .. } => Exit {
                pid,
                generation,
                note: "the backend went away with the engine still running".to_string(),
            },
            RunState::Down => Exit {
                pid: 0,
                generation: Generation(0),
                note: "the backend went away without ever starting an engine".to_string(),
            },
        }
    }

    /// Send [`Command::Stop`] to the live owner and wait for its answer,
    /// bounded by the stop ladder plus [`STOP_SLACK`]. `None` when the owner
    /// is gone (nothing left to stop) or never answered.
    async fn stop_running(&self) -> Option<Result<StopOutcome, String>> {
        let tx = self.commands()?;
        request_stop(&tx, self.bounds.stop).await
    }
}

/// Stop the child through the ladder and report the outcome: the whole ladder
/// runs on a blocking thread ([`stop`] waits on the child), never on the
/// runtime.
async fn request_stop(tx: &mpsc::Sender<Command>, stop_bounds: StopBounds) -> Option<Result<StopOutcome, String>> {
    let (reply, answered) = oneshot::channel();
    // Getting the command across is itself a bounded wait: a queue that will
    // not take it in [`STOP_SLACK`] means an owner that is not serving, which
    // is a failed end and not a silent success.
    let queued = tokio::time::timeout(STOP_SLACK, tx.send(Command::Stop { reply })).await;
    match queued {
        Err(_) => Some(Err("the engine's owner task is not taking commands".to_string())),
        // The owner ended: it stopped the child on its way out.
        Ok(Err(_)) => None,
        Ok(Ok(())) => {
            let ladder = stop_bounds.quit.unwrap_or(Duration::ZERO) + stop_bounds.term + stop_bounds.kill + STOP_SLACK;
            match tokio::time::timeout(ladder, answered).await {
                Ok(Ok(outcome)) => Some(outcome),
                // The owner died mid-ladder or never answered: the ladder's own
                // bound was spent, so nothing more is owed to the caller.
                Ok(Err(_)) | Err(_) => None,
            }
        }
    }
}

/// The one owner of a child process: the sole holder of its [`Supervised`]
/// handle, the only writer of the state that describes it, and the only task
/// that may signal it.
struct Owner {
    /// The child, taken out to run a blocking ladder and put back after.
    child: Option<Supervised>,
    /// The engine's own pid.
    pid: u32,
    /// The generation this process was started under.
    generation: Generation,
    /// The child's log file, for the death note.
    log_path: PathBuf,
    /// The deadlines this child runs on.
    bounds: LifeBounds,
    /// Where lifecycle states go.
    run: watch::Sender<RunState>,
}

impl Owner {
    /// Serve the child until it is gone: reap it on every [`REAP_POLL`], take
    /// commands between the polls, and stop it when the command channel closes
    /// (the backend was dropped) so that no child outlives its owner. The
    /// `Running` state of this child is the backend's own publication; this
    /// task only ever reports the ready stamp and the death.
    async fn run(mut self, mut commands: mpsc::Receiver<Command>) {
        loop {
            tokio::select! {
                command = commands.recv() => {
                    match command {
                        Some(Command::Ready { at }) => {
                            self.run.send_if_modified(|state| match state {
                                RunState::Running { ready_since, .. } => {
                                    *ready_since = Some(at);
                                    true
                                }
                                RunState::Down | RunState::Exited(_) => false,
                            });
                        }
                        Some(Command::Stop { reply }) => {
                            let outcome = self.stop_child().await;
                            let _ = reply.send(match &outcome {
                                Ok(outcome) => Ok(outcome.clone()),
                                Err(note) => Err(note.clone()),
                            });
                            if matches!(outcome, Ok(StopOutcome::Exited { .. } | StopOutcome::Killed { .. })) {
                                return;
                            }
                        }
                        // The backend is gone: leave nothing running behind it.
                        None => {
                            let _ = self.stop_child().await;
                            return;
                        }
                    }
                }
                () = tokio::time::sleep(REAP_POLL) => {
                    if self.reap_once().await {
                        return;
                    }
                }
            }
        }
    }

    /// One non-blocking poll of the child: true when it is gone and the
    /// `Exited` state was published.
    async fn reap_once(&mut self) -> bool {
        let Some(child) = self.child.take() else {
            return false;
        };
        let log_path = self.log_path.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            let mut child = child;
            let note = match child.reap() {
                Ok(Some(status)) => Some(death_note_of(&log_path, &ExitSummary::of(&status))),
                Ok(None) => None,
                Err(e) => Some(format!("the engine could not be waited for: {e}")),
            };
            (child, note)
        })
        .await;
        let (child, note) = match outcome {
            Ok(pair) => pair,
            // The blocking task died with the child handle: the process is
            // unrecoverable here; the parent-death signal the spawn installed
            // (`setpriv --pdeathsig`, plan §6 P1) is what keeps it from
            // outliving the router.
            Err(e) => {
                self.run
                    .send(RunState::Exited(Exit {
                        pid: self.pid,
                        generation: self.generation,
                        note: format!("the reaper died: {e}"),
                    }))
                    .ok();
                return true;
            }
        };
        self.child = Some(child);
        if let Some(note) = note {
            self.run
                .send(RunState::Exited(Exit {
                    pid: self.pid,
                    generation: self.generation,
                    note,
                }))
                .ok();
            return true;
        }
        false
    }

    /// Run the stop ladder, publish `Exited` when the child ended, and answer
    /// how it ended. A child that survives the ladder (`Stuck`) keeps its
    /// `Running` state: the replica still owns the process.
    async fn stop_child(&mut self) -> Result<StopOutcome, String> {
        let Some(child) = self.child.take() else {
            return Ok(StopOutcome::Exited {
                status: ExitSummary {
                    code: None,
                    signal: None,
                },
            });
        };
        let bounds = self.bounds.stop;
        let log_path = self.log_path.clone();
        let outcome = tokio::task::spawn_blocking(move || {
            let mut child = child;
            let outcome = stop(&mut child, &bounds);
            let note = match &outcome {
                Ok(StopOutcome::Exited { status } | StopOutcome::Killed { status }) => {
                    Some(death_note_of(&log_path, status))
                }
                // Still running (the ladder ran out) or the ladder failed: the
                // process lives on and no death note belongs to it.
                Ok(StopOutcome::Stuck { .. }) | Err(_) => None,
            };
            (child, outcome, note)
        })
        .await;
        let (child, outcome, note) = match outcome {
            Ok(triple) => triple,
            Err(e) => return Err(format!("the stop task died: {e}")),
        };
        self.child = Some(child);
        let outcome = outcome.map_err(|e| format!("stopping the engine failed: {e}"))?;
        if let Some(note) = note {
            self.run
                .send(RunState::Exited(Exit {
                    pid: self.pid,
                    generation: self.generation,
                    note,
                }))
                .ok();
        }
        Ok(outcome)
    }
}

/// The stable launch fingerprint: the rendered argv, then the rendered env in
/// the profile's own order, then the working directory the profile names (the
/// child inherits the router's cwd when it names none — `SpawnRequest` carries
/// no cwd, plan §6 P1). The same profile and spec always render the same text,
/// which is what makes a resident reusable.
fn fingerprint_of(argv: &[String], env: &[(String, String)], cwd: Option<&Path>) -> String {
    let env_text: Vec<String> = env.iter().map(|(name, value)| format!("{name}={value}")).collect();
    let cwd_text = cwd.map_or_else(|| "inherited".to_string(), |dir| dir.display().to_string());
    format!("argv {}\nenv {}\ncwd {}", argv.join(" "), env_text.join(" "), cwd_text)
}

/// A [`Duration`] as [`EngineError::TimedOut::after_s`]: whole seconds rounded
/// up, so a sub-second test bound is never reported as the lie of `0 s`.
fn whole_secs(bound: Duration) -> u64 {
    u64::try_from(bound.as_millis().div_ceil(1_000)).unwrap_or(u64::MAX)
}

impl Backend for OpenAiChildBackend {
    /// Start the engine: refuse a second process and a reused generation,
    /// render the profile's argv/env, pick a port the router did not name,
    /// spawn through the supervisor, report the pid tree, and poll the
    /// profile's health endpoint until the engine says ready.
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.start_engine(spec, generation, on_spawn)
    }

    /// End the engine and release its GPU/RAM, keeping the launch config:
    /// the stop ladder, `Stuck` when the child survives it.
    fn unload(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.stop_engine()
    }

    /// End the process without a GPU-state promise: for this adapter the same
    /// ladder as [`Backend::unload`] (nothing here ever parked a state).
    fn evict(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.stop_engine()
    }

    /// The engine's running health, from its own health endpoint.
    fn health(&self) -> impl Future<Output = EngineResult<Health>> + Send {
        self.health_engine()
    }

    /// Resolves once the current process is gone: its pid, its generation and
    /// the death note. A start made afterwards leaves a later call waiting for
    /// that next process instead — the watch carries one process at a time.
    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.exited_engine()
    }

    /// One request's generation: LB4 run (b).
    fn generate(
        &self,
        lease: crate::generate::Lease,
        request: crate::generate::GenRequest,
    ) -> impl Future<Output = EngineResult<crate::generate::GenStream>> + Send {
        let _ = (lease, request);
        std::future::ready(Err(EngineError::Unsupported("generate")))
    }

    /// Park: the checkpoint calls are run (b)'s, and the profile's sleep is
    /// not driven here at all.
    fn park(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        let _ = fits;
        std::future::ready(Err(EngineError::Unsupported("park")))
    }

    /// Wake a parked engine: run (b).
    fn wake(&self, free_mib: &[(u32, u64)]) -> impl Future<Output = EngineResult<()>> + Send {
        let _ = free_mib;
        std::future::ready(Err(EngineError::Unsupported("wake")))
    }

    /// Sleep: run (b).
    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        let _ = fits;
        std::future::ready(Err(EngineError::Unsupported("sleep")))
    }

    /// Wake an engine put to sleep by [`Backend::sleep`]: run (b).
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        std::future::ready(Err(EngineError::Unsupported("wake_from_sleep")))
    }

    /// What the profile says the engine can do. `can_unload` is true because
    /// the stop ladder (TERM/KILL) can always end the process; parking and
    /// the VRAM reserve need engine calls this adapter does not make.
    fn capabilities(&self) -> Capabilities {
        let caps = &self.profile.caps;
        Capabilities::new()
            .with_can_unload(true)
            .with_can_park(false)
            .with_can_sleep(self.profile.sleep.is_some())
            .with_can_vram(false)
            .with_vision(caps.vision)
            .with_tools(caps.tools)
            .with_logprobs(caps.logprobs)
            .with_grammar(caps.grammar)
            .with_prompt_cache(caps.prompt_cache)
    }

    /// Why the process last ended: the note of the `Exited` state, `None`
    /// while one runs or when none ever ended.
    fn death_note(&self) -> Option<String> {
        match self.state() {
            RunState::Exited(exit) => Some(exit.note),
            RunState::Down | RunState::Running { .. } => None,
        }
    }

    /// The size of the weights file the last start was given, when it is a
    /// readable file. `None` before any start, and for a path that is not a
    /// file (an engine served from a directory or a remote store).
    fn weights_bytes(&self) -> Option<u64> {
        let path = self.launch.borrow().as_ref().map(|launch| launch.model_path.clone())?;
        let meta = std::fs::metadata(&path).ok()?;
        meta.is_file().then_some(meta.len())
    }

    /// The launch configuration: the rendered argv + env + cwd of the last
    /// start (stable for the same profile and spec, kept across the child's
    /// end). Before any start the model is not known yet — it arrives with the
    /// spec — so this answers the profile name alone.
    fn launch_fingerprint(&self) -> String {
        self.launch.borrow().as_ref().map_or_else(
            || {
                format!(
                    "{}: never started (the model and its words arrive with the launch spec)",
                    self.profile.name
                )
            },
            |launch| launch.fingerprint.clone(),
        )
    }
}
