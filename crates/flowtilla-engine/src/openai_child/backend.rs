//! The generic adapter's backend: one OpenAI-compatible engine run as a child
//! process, driven through the process supervisor (plan §6 P1) and its own
//! HTTP port (`probe`).
//!
//! One instance is one replica (plan §6 LB4). The state of the child lives in
//! a `tokio::sync::watch` sender: every reader `borrow()`s the value and drops
//! the borrow before any `.await` (the workspace bans `Mutex`/`RwLock`, and a
//! watch borrow held across an await would hold the value's read lock). The
//! child process itself has exactly ONE owner: a dedicated `std` thread that
//! forked the child itself, reaps it on a 100 ms tick and takes stop commands
//! over a `std::sync::mpsc`, so no two tasks ever signal or reap the same pid.
//!
//! Why a `std` thread and not a tokio task or a blocking-pool job:
//! `PR_SET_PDEATHSIG` follows the THREAD that forked (plan §6 P1,
//! `process/spawn.rs`: "the adapter should spawn from a long-lived task, as
//! the Python's anchor thread does", `serve/engine/lifeline.py` L9-13). A
//! tokio blocking-pool thread is retired after ~10 s of idleness, and the
//! engine would take its parent-death signal then while the router lives —
//! so this adapter keeps one named thread per process, exactly the anchor
//! thread the Python keeps (`serve/engine/process.py` spawns from one such
//! thread too).
//!
//! Python: the `ProcessEngine` of `serve/engine/process.py` behind
//! `serve/service.py` — `restart()`, `alive()`, `unload()`, `death_note()` —
//! but driving an HTTP engine's signals and health URL instead of Basalt's
//! stdio protocol (plan §4: "spawn on given cards, wait for a health
//! endpoint").

use std::collections::BTreeMap;
use std::future::Future;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::time::{Duration, Instant};

use tokio::sync::{oneshot, watch};

use flowtilla_config::profile::{EngineProfile, SleepCalls};

use crate::backend::{
    Backend, Exit, Generation, Health, LaunchSpec, Metrics, ParkCheck, ParkOutcome, Parked, Ready, SlotRow,
    SpawnReport, Spawned,
};
use crate::capabilities::Capabilities;
use crate::outcome::{EngineError, EngineResult};
use crate::process::exit::ExitSummary;
use crate::process::logs::death_note_of;
use crate::process::port::{is_reserved, pick_port};
use crate::process::reaper::{sweep, Scope};
use crate::process::spawn::{spawn, SpawnRequest, Stdin, Stdout, Supervised};
use crate::process::stop::{stop, StopBounds, StopOutcome};
use crate::process::tree::read_tree;

use super::probe;
use super::profile::{launch_cwd, render_argv, render_env};
use super::stream;

/// How often the owner thread ticks: [`std::sync::mpsc::Receiver::recv_timeout`]
/// doubles as the reap poll (a `try_wait`, free while the child runs), so a
/// process that died on its own is reported within this interval.
const REAP_POLL: Duration = Duration::from_millis(100);

/// Slack added to a stop ladder's own bound when waiting for its answer: the
/// ladder bounds the rungs, the slack covers the owner thread's scheduling,
/// so no wait here is unbounded.
const STOP_SLACK: Duration = Duration::from_secs(5);

/// The bound of the wait for the owner thread to report its fork/exec. The
/// thread runs `spawn` and one `/proc` scan itself and waits on no other
/// process; the bound exists so that no await on `start`'s path is open-ended,
/// and covers a pathologically slow exec. On the bound the state goes `Down`
/// (no pid is known) — and no child is orphaned either way: the owner thread
/// holds the `Supervised` from the moment of the fork and stops the child when
/// this backend's command sender goes away.
const SPAWN_REPLY: Duration = Duration::from_secs(30);

/// How long a data-plane call whose probe error could mean "the process went
/// away under us" waits for the owner thread to publish the child's end BEFORE
/// mapping the error: three [`REAP_POLL`] ticks, so a process that died just
/// after a tick is still seen dying. It is a reap window and nothing more: a
/// wedged engine whose port stopped answering pays it once per failed call and
/// then gets the call's own error, so no wait here is open-ended.
const DEATH_WAIT: Duration = REAP_POLL.saturating_mul(3);

/// The one command the owner thread takes for the child it owns. The ready
/// stamp is not a command: the readiness loop and every `health` answer
/// publish it into the watch themselves (`send_modify`), so the owner's queue
/// can never delay it.
enum Command {
    /// End the child through the stop ladder and report how it ended.
    Stop {
        /// Where the outcome goes: `Err` only when the ladder itself failed.
        reply: oneshot::Sender<Result<StopOutcome, String>>,
    },
}

/// The lifecycle state of the child. Readers `borrow()` it and NEVER hold the
/// borrow across an `.await`. The writers are: `start` (claims `Starting`,
/// restores on a failure that spawned nothing), the owner thread (`Running`,
/// `Exited`), and `health`/the readiness loop (`send_modify` on the ready
/// stamps of a `Running` process) — and `send_if_modified`/`send_modify` only
/// touch the states each of them is allowed to touch, so no writer can lose
/// another's transition.
#[derive(Debug, Clone, PartialEq)]
pub enum RunState {
    /// No process: never started, a launch that failed before the fork, or a
    /// spawn whose owner thread never got a pid.
    Down,
    /// A start claimed this backend and has not reported a pid yet. It ends
    /// as `Running` (the thread forked), `Down` (no process ever existed) or
    /// `Exited` (the pid came and went before `start` noticed).
    Starting {
        /// The generation the router gave this start.
        generation: Generation,
    },
    /// A process exists (ready or still loading): its pid tree, the
    /// generation the router gave this start, the address its HTTP port
    /// listens on, its ready stamps and the launch fingerprint. Both stamps
    /// are microseconds since the backend was made `born` — a plain u64, so
    /// a stamp older than `u32::MAX` microseconds (71 min) stays exact.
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
        /// When this process first answered ready, in microseconds since
        /// `born`; `None` until it does. The first ready is the one kept.
        ready_since: Option<u64>,
        /// When a health probe LAST answered ready, microseconds since
        /// `born`; `None` until one does. Per process: a restart gets a
        /// fresh `Running` and can never see the old process's stamp.
        last_ready: Option<u64>,
        /// The stable launch fingerprint: rendered argv + env + cwd joined.
        fingerprint: String,
    },
    /// The last process ended: its pid, its generation, the death note, and
    /// whether the end was one this adapter asked for (`unload`, `evict`, a
    /// cancelled or timed-out start, the backend's drop) or the process
    /// ended on its own — the distinction [`Backend::death_note`] answers.
    Exited {
        /// The ended process: pid, generation and death note.
        exit: Exit,
        /// True when this adapter ended it on request.
        by_request: bool,
    },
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
    /// The per-frame bound of a streamed reply and the bound of the
    /// checkpoint sleep call: [`crate::bounds::STREAM_STALL_S`].
    pub stall: Duration,
    /// The bound of the wait for a reply's response head (connect, send and
    /// the head together: a long prefill is legitimate here) and of the wake
    /// call that reloads the weights: [`crate::bounds::FIRST_TOKEN_S`].
    pub first_token: Duration,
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
            stall: Duration::from_secs(crate::bounds::STREAM_STALL_S),
            first_token: Duration::from_secs(crate::bounds::FIRST_TOKEN_S),
            stop: StopBounds::from_bounds(),
        }
    }

    /// The whole time a stop ladder may take, plus [`STOP_SLACK`]: the bound
    /// of the wait for its answer, and the `after_s` a lost answer is
    /// reported with.
    #[must_use]
    pub fn stop_bound(&self) -> Duration {
        self.stop.quit.unwrap_or(Duration::ZERO) + self.stop.term + self.stop.kill + STOP_SLACK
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
    /// The child's lifecycle state; see [`RunState`] for who writes what.
    run: watch::Sender<RunState>,
    /// The command channel to the owner thread of the current child. It
    /// lives here (and not in a field a `&self` method could not set)
    /// because [`Backend::start`] takes `&self` and a watch `send`s through
    /// `&self`; the owner thread holds the receiving half and ends — after
    /// stopping its child — when this sender goes, which is how a dropped
    /// backend stops its child even though a `std` thread cannot be
    /// cancelled by a runtime's shutdown.
    ctl: watch::Sender<Option<Sender<Command>>>,
    /// What the last launch named itself: the fingerprint and the weights
    /// file, kept across the child's end so [`Backend::launch_fingerprint`]
    /// stays stable and [`Backend::weights_bytes`] keeps its answer.
    launch: watch::Sender<Option<Launch>>,
    /// The instant the backend was made: the zero point of the ready stamps.
    born: Instant,
    /// The highest generation [`Backend::exited`] has already returned, 0
    /// when none. A watcher armed before a restart ignores the old process's
    /// `Exited` this way and waits for the new one.
    last_reported: AtomicU64,
    /// The last generation handed to a successful claim. The router's counter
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
    _ctl_seen: watch::Receiver<Option<Sender<Command>>>,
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
    /// The name the engine serves the model under: the rendered `--alias`
    /// (the spec's alias), else the spec's model — what a request's chat
    /// body names as `model`.
    served: String,
}

/// A ready stamp of microseconds since `born`, gap to `now` as a
/// [`Duration`]: saturating, so a stamp that never came is never an
/// underflow. A pure function of two plain numbers so the arithmetic that
/// used to run through a `u32` (and broke past 71 min of uptime) has a unit
/// test — `ready_gap(2 h in micros, 2 h in micros + 1000)` is 1 ms.
#[must_use]
pub fn ready_gap(stamp_micros: u64, now_micros: u64) -> Duration {
    Duration::from_micros(now_micros.saturating_sub(stamp_micros))
}

/// The rendered launch (argv, env, chosen port, fingerprint) or the `Start`
/// text of the refusal — everything [`OpenAiChildBackend::plan_launch`]
/// answers, kept out of its signature for clarity.
type LaunchPlan = Result<(Vec<String>, Vec<(String, String)>, u16, String), String>;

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
            last_reported: AtomicU64::new(0),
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
    #[must_use]
    pub fn state(&self) -> RunState {
        self.run.borrow().clone()
    }

    /// The ready-stamp unit: microseconds since `born`, saturated (an `u64`
    /// of micros runs 500 000 years, the saturation is only for form).
    fn stamp_now(&self, at: Instant) -> u64 {
        let micros = at.saturating_duration_since(self.born).as_micros();
        u64::try_from(micros).unwrap_or(u64::MAX)
    }

    /// The command sender of the live owner thread, when a start has claimed
    /// this backend or a child runs.
    fn commands(&self) -> Option<Sender<Command>> {
        match self.state() {
            RunState::Running { .. } | RunState::Starting { .. } => self.ctl.borrow().clone(),
            RunState::Down | RunState::Exited { .. } => None,
        }
    }

    /// Pick the port, then render argv/env from it — every refusal here
    /// happens before the fork, so a failure needs to clean nothing up. The
    /// port is settled FIRST because `{port}` renders FROM the spec: a launch
    /// the router gave no port gets the picked one rendered into argv/env, so
    /// the child and the readiness poll name the same port. The FINGERPRINT
    /// is built from argv/env rendered with the spec's OWN port, not the
    /// picked one: a spec with no port renders `{port}` as `0` ("the router
    /// named no port" — 0 is never bound, it only enters the fingerprint
    /// text), so the same profile and spec always render the same fingerprint
    /// and two portless starts of one launch never split into two resident
    /// identities ([`fingerprint_of`], [`Backend::launch_fingerprint`]). No
    /// EADDRINUSE retry calls this yet (`process::port::is_address_in_use`
    /// has no caller); a picked port taken between the pick and the child's
    /// bind fails the start.
    ///
    /// The ALIAS is settled at the same place and by the same rule, because
    /// `{alias}` renders FROM the spec too: a launch the router gave no alias
    /// gets the model's name rendered into argv/env, so a profile that writes
    /// `--alias {alias}` (llama-server's word) launches instead of being
    /// refused, and an alias the spec did give wins.
    fn plan_launch(&self, spec: &LaunchSpec) -> LaunchPlan {
        let port = match spec.port {
            Some(port) => {
                if is_reserved(port) {
                    return Err(format!(
                        "port {port} is one of the reserved ports {:?}, a child never takes it",
                        crate::process::port::RESERVED_PORTS
                    ));
                }
                port
            }
            None => pick_port().map_err(|e| format!("no free port for the engine: {e}"))?,
        };
        // The alias is filled exactly where the port is filled, for the
        // rendered argv/env AND for the fingerprint spec, with the same default
        // the served name takes in `start_engine` (`spec.alias.clone()
        // .unwrap_or_else(|| spec.model.clone())`, this file's line 530): the
        // child is told to serve under the name the router reports, and an
        // explicit `spec.alias` wins over it.
        let planned = spec
            .clone()
            .with_port(Some(port))
            .with_alias(Some(spec.alias.clone().unwrap_or_else(|| spec.model.clone())));
        let argv = render_argv(&self.profile, &planned)?;
        let env = render_env(&self.profile, &planned)?;
        let named = spec
            .clone()
            .with_port(Some(spec.port.unwrap_or(0)))
            .with_alias(Some(spec.alias.clone().unwrap_or_else(|| spec.model.clone())));
        let fingerprint = fingerprint_of(
            &render_argv(&self.profile, &named)?,
            &render_env(&self.profile, &named)?,
            launch_cwd(&self.profile).as_deref(),
        );
        Ok((argv, env, port, fingerprint))
    }

    /// The body of [`Backend::start`]: the atomic claim, the checks, the
    /// owner thread that forks, the pid report and the readiness poll.
    async fn start_engine(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> EngineResult<Ready> {
        // (M2) The claim is atomic and happens before ANY await: two
        // concurrent starts cannot both pass a check-then-set, exactly one
        // of them ever reaches a fork.
        let mut prior = RunState::Down;
        let claimed = self.run.send_if_modified(|s| {
            let free = matches!(s, RunState::Down | RunState::Exited { .. });
            if free {
                prior = s.clone();
                *s = RunState::Starting { generation };
            }
            free
        });
        if !claimed {
            return Err(EngineError::Start(match self.state() {
                RunState::Running { .. } => "already running".to_string(),
                RunState::Starting { .. } => "already starting".to_string(),
                // A racing start gave up in the window between our failed
                // claim and reading the state again.
                RunState::Down | RunState::Exited { .. } => "the previous start just gave up, retry".to_string(),
            }));
        }
        // The generation is the caller's and is never reused: `fetch_max` only
        // ever raises the high-water mark. A refused start restores the state
        // it claimed from, but the generation stays spent (a generation is
        // never tried twice, not even after a failed start).
        let previous = self.last_generation.fetch_max(generation.0, Ordering::SeqCst);
        if previous >= generation.0 {
            self.run.send(prior).ok();
            return Err(EngineError::Start(format!(
                "generation {} was already used",
                generation.0
            )));
        }
        let (argv, env, port, fingerprint) = match self.plan_launch(spec) {
            Ok(plan) => plan,
            Err(note) => {
                self.run.send(prior).ok();
                return Err(EngineError::Start(note));
            }
        };
        // The child is probed on the loopback: the profiles all bind `--host`
        // there (LB1), and `pick_port` binds the same address it hands back.
        let addr = SocketAddr::from(([127, 0, 0, 1], port));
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
            // Its stdout stays in the log: the pipe is the Basalt adapter's
            // opt-in (`Stdout::Piped`), not this child's (LA4).
            stdout: Stdout::Log,
            // The working directory the profile names (Maya runs its launcher
            // from its checkout); `None` inherits the router's cwd. The owner
            // thread forks with it: `spawn` refuses a cwd that does not exist
            // before the fork, as a start error.
            cwd: launch_cwd(&self.profile),
        };
        // Unbounded: `send` is then a non-blocking hand-off, so delivering a
        // Stop costs no await of its own — only the ladder's answer is waited
        // for, and bounded.
        let (tx, rx) = mpsc::channel::<Command>();
        let (reply_tx, reply_rx) = oneshot::channel::<Result<(u32, Vec<u32>), String>>();
        self.ctl.send(Some(tx.clone())).ok();
        let owner = Owner {
            rx,
            reply: reply_tx,
            run: self.run.clone(),
            request,
            generation,
            addr,
            fingerprint: fingerprint.clone(),
            bounds: self.bounds,
            log_path: self.log_path(),
        };
        if let Err(note) = Self::spawn_owner(format!("openai-child-{}", self.log_name), owner) {
            self.ctl.send(None).ok();
            self.run.send(prior).ok();
            return Err(EngineError::Start(note));
        }
        // The owner thread forks on its own thread (H2: `PR_SET_PDEATHSIG`
        // anchors to the thread that forked) and publishes the `Running`
        // state itself right after the fork, before answering here: the one
        // writer of `Running`/`Exited` for this generation is the thread
        // that owns the process, so a child that dies at once can never be
        // covered back over by `start` publishing its own `Running`.
        let (_pid, pids) = match tokio::time::timeout(SPAWN_REPLY, reply_rx).await {
            Err(_) => {
                // No answer inside [`SPAWN_REPLY`]: no pid is known, so the
                // state goes Down (C: `Exited` needs a pid to name). Stop is
                // still sent — if the thread forked after all, it owns the
                // child and ends it on this command.
                let (abandon, _gone) = oneshot::channel();
                let _ = tx.send(Command::Stop { reply: abandon });
                self.run.send(RunState::Down).ok();
                return Err(EngineError::TimedOut {
                    op: "start",
                    after_s: whole_secs(SPAWN_REPLY),
                });
            }
            Ok(Err(_)) => {
                self.run.send(RunState::Down).ok();
                return Err(EngineError::Start(
                    "the engine's owner thread died before it reported the spawn".to_string(),
                ));
            }
            Ok(Ok(Err(note))) => {
                // The thread published Down before answering: no process
                // ever existed (C: Down when no process existed).
                return Err(EngineError::Start(note));
            }
            Ok(Ok(Ok(spawned))) => spawned,
        };
        // (M1) From here on the child EXISTS and the thread owns it. If this
        // future is dropped before readiness succeeds, the guard ends the
        // child through the owner thread (fire and forget): a dropped start
        // never leaves a child behind, and a `std` thread is never cancelled
        // by a runtime shutdown.
        let mut guard = StopOnDrop { tx, armed: true };
        self.launch
            .send(Some(Launch {
                fingerprint: fingerprint.clone(),
                model_path: PathBuf::from(spec.model_path.as_str()),
                served: spec.alias.clone().unwrap_or_else(|| spec.model.clone()),
            }))
            .ok();
        on_spawn(Spawned { pids, generation });
        self.wait_until_ready(addr, &mut guard).await
    }

    /// The owner thread: one dedicated, named `std` thread per child process
    /// (`PLANT_TARGET(h)`: the fork must NOT move back to `spawn_blocking` —
    /// the blocking pool retires its idle threads after ~10 s, and
    /// `PR_SET_PDEATHSIG` would then kill the engine while the router
    /// lives). Its spawn error is a `Start` error, never a panic.
    fn spawn_owner(name: String, owner: Owner) -> Result<(), String> {
        std::thread::Builder::new()
            .name(name)
            .spawn(move || owner.run())
            .map(|_| ())
            .map_err(|e| format!("the engine's owner thread could not start: {e}"))
    }

    /// Readiness: poll the profile's health endpoint until it says ready, the
    /// child ends, or the startup bound runs out. A start that ends on the
    /// deadline stops the child it spawned and disarms the guard — it ran the
    /// bounded stop itself. If that stop came back `Stuck` or with a ladder
    /// error, `start` still answers `TimedOut` (the readiness bound is the
    /// failure), the state keeps `Running` with that pid (the replica still
    /// owns the process — `health` says so and `death_note` stays `None`),
    /// and no death note is claimed for a process that never ended.
    async fn wait_until_ready(&self, addr: SocketAddr, guard: &mut StopOnDrop) -> EngineResult<Ready> {
        let bounds = self.bounds;
        let deadline = tokio::time::Instant::now() + bounds.ready;
        loop {
            if let RunState::Exited { exit, .. } = self.state() {
                guard.armed = false;
                return Err(EngineError::Start(exit.note));
            }
            match probe::health(addr, &self.profile.health, bounds.probe).await {
                Health::Ready => {
                    self.stamp_ready();
                    // LB4 run (b): when the profile serves `/slots`, one
                    // bounded read gives the engine's own facts — the slot
                    // count is the number of rows, the context the largest
                    // `n_ctx`. No endpoint, or a read that fails, keeps the
                    // minimum a router needs to place one request at a time
                    // (1 slot) and no context claim (0): a readiness must not
                    // hinge on a slot table.
                    //
                    // `Ready.slots` is never 0, not even for an EMPTY `/slots`
                    // array: an engine that answers before its slots are open
                    // (while it reloads, say) is still a replica the router can
                    // give one request to, and 0 slots would make it unusable.
                    // The 1 is a readiness minimum, never a concurrency limit —
                    // and for `vLLM` and `SGLang`, which serve no `/slots` at
                    // all (`profiles/vllm.json`, `profiles/sglang.json`) and so
                    // always report 1 here, the router must not read it as one
                    // either: their concurrency is continuous batching, which no
                    // readiness figure states.
                    let (slots, max_context) = match self.profile.slots.as_ref() {
                        Some(endpoint) => match probe::slots(addr, endpoint, bounds.probe).await {
                            Ok(rows) => {
                                let count = u32::try_from(rows.len().max(1)).unwrap_or(u32::MAX);
                                let largest = rows.iter().map(|row| row.n_ctx).max().unwrap_or(0);
                                (count, largest)
                            }
                            Err(_) => (1, 0),
                        },
                        None => (1, 0),
                    };
                    // (M1) The hand-over is the LAST thing readiness does: a
                    // start future dropped DURING the `/slots` read above still
                    // owes its stop, and gets it.
                    guard.armed = false;
                    return Ok(Ready {
                        slots,
                        max_context,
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
                guard.armed = false;
                let _ = request_stop(&guard.tx, bounds.stop).await;
                return Err(EngineError::TimedOut {
                    op: "start",
                    after_s: whole_secs(bounds.ready),
                });
            }
            tokio::time::sleep(bounds.poll).await;
        }
    }

    /// Publish "answered ready now" into the `Running` state: the first ready
    /// is kept as `ready_since`, every one refreshes `last_ready`. A
    /// `send_modify` on the watch: no lock of ours, no await, and a state
    /// that moved out of `Running` keeps its own counsel (false).
    fn stamp_ready(&self) {
        let stamp = self.stamp_now(Instant::now());
        self.run.send_if_modified(|s| match s {
            RunState::Running {
                ready_since,
                last_ready,
                ..
            } => {
                let changed = ready_since.is_none() || *last_ready != Some(stamp);
                if ready_since.is_none() {
                    *ready_since = Some(stamp);
                }
                *last_ready = Some(stamp);
                changed
            }
            RunState::Down | RunState::Starting { .. } | RunState::Exited { .. } => false,
        });
    }

    /// The address of the running child, or the [`EngineError::Died`] a data
    /// plane call answers for a state that has no process: the death note of
    /// one that ended, the words "not running" while none runs (and none has
    /// ever run, or a start has not reached its fork yet).
    fn running_addr(&self) -> EngineResult<SocketAddr> {
        match self.state() {
            RunState::Running { addr, .. } => Ok(addr),
            RunState::Exited { exit, .. } => Err(EngineError::Died { note: exit.note }),
            RunState::Starting { .. } | RunState::Down => Err(EngineError::Died {
                note: "not running".to_string(),
            }),
        }
    }

    /// Whether a data-plane probe error can mean "the process went away during
    /// the call" instead of "the engine answered and refused": the probe gives
    /// [`EngineError::TimedOut`] when the engine stopped answering and
    /// [`EngineError::Failed`] with `status: None` for a refused connect or a
    /// connection the engine broke (`openai_child/probe.rs`) — both are also
    /// exactly how a process that dies mid-call fails. An error that carries an
    /// HTTP status came from a live engine and is never a death.
    fn error_may_mean_death(e: &EngineError) -> bool {
        match e {
            EngineError::TimedOut { .. } | EngineError::Failed { status: None, .. } => true,
            EngineError::Failed { status: Some(_), .. }
            | EngineError::Start(_)
            | EngineError::Died { .. }
            | EngineError::Stuck { .. }
            | EngineError::WakeBlocked { .. }
            | EngineError::Unsupported(_)
            | EngineError::Busy
            | EngineError::Asleep => false,
        }
    }

    /// The adapter's own answer for a data-plane call that failed:
    /// [`error_or_death`] on the backend's own run state — the probe's error
    /// while the process lives, `Died` with the death note once the owner
    /// thread has published the child's end, including the end it publishes
    /// within [`DEATH_WAIT`] after the call failed.
    async fn probe_error_or_death(&self, e: EngineError) -> EngineError {
        error_or_death(self.run.subscribe(), e).await
    }

    /// The recovery of a sleep that ran out [`LifeBounds::stall`]: with
    /// `mode=wait` the engine lets the running requests finish AFTER the client
    /// disconnected and then puts the weights away — the disconnect does not
    /// cancel the sleep (`vLLM` 0.33.0, `vllm/entrypoints/serve/dev/sleep/api_router.py`)
    /// — so a timed-out `sleep` would otherwise leave an engine that goes to
    /// sleep later while the router believes it awake. One wake call (bounded by
    /// twice [`LifeBounds::probe`], the recovery gets more room than a plain
    /// probe but not the sleep's full bound) brings it back to a known awake
    /// state before the answer goes out.
    ///
    /// The answer names the timeout AND what the recovery did:
    /// [`EngineError::TimedOut`] is fixed-shape (`op` + `after_s`) and cannot
    /// carry that, so the error is [`EngineError::Failed`] with `kind: "sleep"`
    /// whose message says which of the two happened — the engine is awake again,
    /// or waking it failed too.
    async fn wake_after_a_timed_out_sleep(&self, addr: SocketAddr, calls: &SleepCalls, after_s: u64) -> EngineError {
        let revival = match probe::wake(addr, calls, self.bounds.probe * 2).await {
            Ok(()) => "the engine was woken again".to_string(),
            Err(e) => format!("waking it again failed: {e}"),
        };
        EngineError::Failed {
            status: None,
            kind: "sleep".to_string(),
            message: format!("sleep timed out after {after_s} s; {revival}"),
        }
    }

    /// The body of [`Backend::generate`] (LB4 run b): the lease rules the
    /// trait asks the engine itself to check, mirrored from `FakeBackend`
    /// (`crate::fake`): a lease of an OLDER generation than the running
    /// process names a launch this engine has left, and one of a NEWER
    /// generation names a process that does not exist yet — both are `Died`.
    /// The request then goes to the child's own port through
    /// [`stream::forward_with_death`](super::stream::forward_with_death),
    /// whose death map is [`error_or_death`] on a `subscribe` clone of the
    /// run state: a child that dies DURING the request ends the stream
    /// `Died`, not the status-less `Failed` its broken connection leaves
    /// (which since `LB3b` would answer 500, while a death is Python's 503
    /// with the restart hint, basalt @ 0db0a4faa serve/handler.py 876-877).
    /// The per-frame bound is
    /// [`LifeBounds::stall`], the wait for the response head (a long prefill
    /// included) [`LifeBounds::first_token`]. The served model name is the
    /// one the launch rendered: the spec's `--alias`, else its model.
    fn generate_engine(
        &self,
        lease: crate::generate::Lease,
        request: crate::generate::GenRequest,
    ) -> EngineResult<crate::generate::GenStream> {
        let (addr, generation) = match self.state() {
            RunState::Running { addr, generation, .. } => (addr, generation),
            RunState::Exited { exit, .. } => return Err(EngineError::Died { note: exit.note }),
            RunState::Starting { .. } | RunState::Down => {
                return Err(EngineError::Died {
                    note: "not running".to_string(),
                })
            }
        };
        if lease.generation < generation.0 {
            return Err(EngineError::Died {
                note: format!(
                    "the request's lease names generation {}, which this engine has left: it runs {}",
                    lease.generation, generation.0
                ),
            });
        }
        if lease.generation > generation.0 {
            return Err(EngineError::Died {
                note: format!(
                    "the request's lease names generation {}, which this engine has not reached: it runs {}",
                    lease.generation, generation.0
                ),
            });
        }
        // The name the engine serves the model under: kept with the launch
        // record at start. The borrow is dropped at the end of this
        // statement — no watch borrow may reach the `spawn` below.
        let model = self
            .launch
            .borrow()
            .as_ref()
            .map_or_else(|| self.profile.name.clone(), |launch| launch.served.clone());
        let (stream, producer) = crate::generate::channel();
        let bounds = self.bounds;
        // The run-state clone the death map waits on: an owned receiver,
        // taken here because the spawned task cannot hold `&self`.
        let run_states = self.run.subscribe();
        tokio::spawn(async move {
            stream::forward_with_death(
                addr,
                &model,
                &request,
                producer,
                bounds.stall,
                bounds.first_token,
                move |e| {
                    let states = run_states.clone();
                    async move { error_or_death(states, e).await }
                },
            )
            .await;
        });
        Ok(stream)
    }

    /// The body of [`Backend::sleep`] (LB4 run b): the profile's checkpoint
    /// sleep call, with the RAM-room check asked FIRST — a refusal changes
    /// nothing and reaches no request to the engine. The measurement handed
    /// to `fits` is empty on purpose: the generic engine reports no RAM
    /// figure (this adapter cannot read a foreign engine's CUDA state), so
    /// the router's own RAM books decide. The bound is
    /// [`LifeBounds::stall`]: vLLM's `POST /sleep?level=1&mode=wait` waits
    /// for the running requests to finish before the weights go (vLLM @
    /// 2ee805b1f, `vllm/entrypoints/serve/sleep/serving.py` — the sleep
    /// defers while requests run), so the call can legitimately outlast a
    /// probe.
    ///
    /// An error is the probe's own [`EngineError`], except that a process which
    /// died during the call is [`EngineError::Died`] with its death note
    /// ([`OpenAiChildBackend::probe_error_or_death`]) — and except a TIMEOUT,
    /// the one failure that leaves the engine in a state this adapter never
    /// asked for: a `mode=wait` sleep goes on draining after the client hung up
    /// and sleeps afterwards. So the engine is woken again before the answer
    /// goes out, and the answer names both halves
    /// ([`OpenAiChildBackend::wake_after_a_timed_out_sleep`]).
    async fn sleep_engine(&self, fits: ParkCheck) -> EngineResult<ParkOutcome> {
        let Some(calls) = self.profile.sleep.clone() else {
            return Err(EngineError::Unsupported("sleep"));
        };
        let addr = self.running_addr()?;
        if !(fits)(Parked {
            ram_mib: None,
            footprint_mib: Vec::new(),
        }) {
            return Ok(ParkOutcome::Refused);
        }
        match probe::sleep(addr, &calls, self.bounds.stall).await {
            Ok(()) => Ok(ParkOutcome::Slept),
            Err(e) => {
                let mapped = self.probe_error_or_death(e).await;
                if let EngineError::TimedOut { after_s, .. } = mapped {
                    return Err(self.wake_after_a_timed_out_sleep(addr, &calls, after_s).await);
                }
                Err(mapped)
            }
        }
    }

    /// The body of [`Backend::wake_from_sleep`] (LB4 run b): the profile's
    /// wake call, bounded by [`LifeBounds::first_token`] (the wake reloads
    /// the weights — the engine answers nothing until it is back, the same
    /// wait a first token pays). An error while the process lives stays the
    /// probe's own `Failed`/`TimedOut` — NEVER `WakeBlocked`: the trait
    /// reserves that for a VRAM-room refusal on a wake path, and this
    /// adapter has no VRAM books and makes no such refusal. If the process died
    /// while the wake was in flight the death outranks the HTTP error: `Died`
    /// with the death note — and a wake whose process died DURING the call reads
    /// as that death too, because the transport error it leaves behind (a broken
    /// connection, a port that stopped answering) is waited out for
    /// [`DEATH_WAIT`], the window in which the owner thread's reap tick publishes
    /// the end ([`OpenAiChildBackend::probe_error_or_death`]). Only a process
    /// that is still `Running` after that window is a live engine that failed
    /// the call, and its probe error is what the caller gets.
    async fn wake_from_sleep_engine(&self) -> EngineResult<()> {
        let Some(calls) = self.profile.sleep.clone() else {
            return Err(EngineError::Unsupported("wake_from_sleep"));
        };
        let addr = self.running_addr()?;
        match probe::wake(addr, &calls, self.bounds.first_token).await {
            Ok(()) => Ok(()),
            Err(e) => Err(self.probe_error_or_death(e).await),
        }
    }

    /// The body of [`Backend::slots`] (LB4 run b): one bounded `/slots` read
    /// of the running child. A profile that serves no slots endpoint answers
    /// [`EngineError::Unsupported`], as a backend without the endpoint has
    /// always answered.
    async fn slots_engine(&self) -> EngineResult<Vec<SlotRow>> {
        let addr = self.running_addr()?;
        let Some(endpoint) = self.profile.slots.as_ref() else {
            return Err(EngineError::Unsupported("slots"));
        };
        probe::slots(addr, endpoint, self.bounds.probe).await
    }

    /// The body of [`Backend::metrics`] (LB4 run b): one bounded `/metrics`
    /// read of the running child, [`EngineError::Unsupported`] without a
    /// metrics endpoint.
    async fn metrics_engine(&self) -> EngineResult<Metrics> {
        let addr = self.running_addr()?;
        let Some(endpoint) = self.profile.metrics.as_ref() else {
            return Err(EngineError::Unsupported("metrics"));
        };
        probe::metrics(addr, endpoint, self.bounds.probe).await
    }

    /// The body of [`Backend::unload`] and [`Backend::evict`]: both end the
    /// process, and the difference between them (giving the GPU state back or
    /// not) only exists for a parked engine, which run (a) never makes.
    ///
    /// A child that was never started, or one that already ended, is a
    /// success for both: nothing is left to release.
    async fn stop_engine(&self) -> EngineResult<()> {
        match self.state() {
            RunState::Running { .. } | RunState::Starting { .. } => {}
            RunState::Down | RunState::Exited { .. } => return Ok(()),
        }
        let Some(tx) = self.commands() else {
            // The claim has not reached a spawn yet (no channel published):
            // there is nothing this call could stop.
            return Ok(());
        };
        match request_stop(&tx, self.bounds.stop).await {
            None => {
                // The owner thread is gone (it stops its child on its way
                // out) or never answered. If the state moved out of
                // Running/Starting, its end is reported; (F) a stop whose
                // outcome stayed unknown is a timeout, never a silent Ok.
                if matches!(self.state(), RunState::Running { .. } | RunState::Starting { .. }) {
                    Err(EngineError::TimedOut {
                        op: "unload",
                        after_s: whole_secs(self.bounds.stop_bound()),
                    })
                } else {
                    Ok(())
                }
            }
            outcome => end_outcome_to_result(outcome, whole_secs(self.bounds.stop_bound())),
        }
    }

    /// The body of [`Backend::health`]: the profile's health probe for a live
    /// child, the death note for one that ended, `Failed("not running")` when
    /// no process was ever started, `Loading` while a start is still in
    /// flight (its thread has not published a process yet).
    ///
    /// `ready_since` in the state is the **first** ready and is never
    /// refreshed; every answer of `Ready` — here and in the startup poll —
    /// refreshes the per-process `last_ready` instead. A `Loading` after the
    /// engine was ready is only tolerated for
    /// [`LifeBounds::loading_after_ready`]: a wedged `SGLang` answers 503 for
    /// ever once its health generation timed out (`SGLang` @ `30fd0df`,
    /// `srt/entrypoints/http_server.py:772-777`), so a 503 also means wedged
    /// and a probe that timed out reads as `Loading` (`probe::health`) — the
    /// deadline is what tells the two apart.
    async fn health_engine(&self) -> EngineResult<Health> {
        let bounds = self.bounds;
        let (addr, ready_since, last_ready) = match self.state() {
            RunState::Running {
                addr,
                ready_since,
                last_ready,
                ..
            } => (addr, ready_since, last_ready),
            RunState::Starting { .. } => return Ok(Health::Loading),
            RunState::Exited { exit, .. } => return Ok(Health::Failed(exit.note)),
            RunState::Down => return Ok(Health::Failed("not running".to_string())),
        };
        match probe::health(addr, &self.profile.health, bounds.probe).await {
            Health::Ready => {
                self.stamp_ready();
                Ok(Health::Ready)
            }
            // A status the profile maps to neither ready nor loading is a
            // broken engine, and the probe already said so.
            Health::Failed(note) => Ok(Health::Failed(note)),
            Health::Loading => {
                let now = self.stamp_now(Instant::now());
                if let Some(quiet) = last_ready.or(ready_since).map(|stamp| ready_gap(stamp, now)) {
                    if ready_since.is_some() && quiet > bounds.loading_after_ready {
                        return Ok(Health::Failed(format!(
                            "not ready for {} s after it was ready",
                            whole_secs(quiet)
                        )));
                    }
                }
                // Before it was ever ready the startup deadline owns the wait,
                // and that deadline belongs to `start`.
                Ok(Health::Loading)
            }
        }
    }

    /// The body of [`Backend::exited`]: resolves with the exit of a process
    /// whose end was not reported yet — never twice for one generation.
    async fn exited_engine(&self) -> Exit {
        let mut rx = self.run.subscribe();
        loop {
            // (H1) The floor is re-read every round: a watcher armed before a
            // restart's `start` ignores the old process's `Exited` (its
            // generation is at or below `last_reported`) and waits for the
            // new one. This is the one unbounded wait by design — waiting for
            // a death can take any long time; everything else here is
            // bounded.
            let floor = self.last_reported.load(Ordering::SeqCst);
            if rx
                .wait_for(|state| matches!(state, RunState::Exited { exit, .. } if exit.generation.0 > floor))
                .await
                .is_err()
            {
                break;
            }
            if let RunState::Exited { exit, .. } = rx.borrow_and_update().clone() {
                // The claim: only the caller that raised `last_reported`
                // past this generation reports it; a co-watcher loops and
                // waits for a newer death.
                let seen = self.last_reported.fetch_max(exit.generation.0, Ordering::SeqCst);
                if exit.generation.0 > seen {
                    return exit;
                }
            }
        }
        // The sender is gone (the backend was dropped): report what the
        // state holds. Cloned out first — the borrow must not outlive the
        // local it is read from, and nothing here may hold one across an await.
        let last = rx.borrow_and_update().clone();
        match last {
            RunState::Exited { exit, .. } => exit,
            RunState::Running { pid, generation, .. } => Exit {
                pid,
                generation,
                note: "the backend went away with the engine still running".to_string(),
            },
            RunState::Starting { generation } => Exit {
                pid: 0,
                generation,
                note: "the backend went away while a start was in flight".to_string(),
            },
            RunState::Down => Exit {
                pid: 0,
                generation: Generation(0),
                note: "the backend went away without ever starting an engine".to_string(),
            },
        }
    }
}

/// The armed state of (M1): a [`start_engine`] future that was cancelled
/// after the fork and before readiness ends its child through the owner
/// thread. Fire and forget — the owner stops the child and publishes the
/// `Exited` state; the receiver of the answer is dropped unread. `Disarmed`
/// paths are: readiness succeeded, the child died, and the readiness
/// deadline (which runs its own bounded stop and leaves a `Stuck` child
/// `Running` by design).
struct StopOnDrop {
    /// The owner thread's command channel.
    tx: Sender<Command>,
    /// Whether dropping still owes a stop.
    armed: bool,
}

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        if self.armed {
            let (reply, _unread) = oneshot::channel();
            let _ = self.tx.send(Command::Stop { reply });
        }
    }
}

/// Map the owner thread's stop answer onto the adapter's error vocabulary
/// (F): an unknown outcome (`None`) is a timeout, a ladder that could not run
/// is `Failed` with kind `unload` — not `Start`, which is only for ends that
/// never began — and a child that survived the ladder is [`EngineError::Stuck`].
fn end_outcome_to_result(outcome: Option<Result<StopOutcome, String>>, stop_after_s: u64) -> EngineResult<()> {
    match outcome {
        None => Err(EngineError::TimedOut {
            op: "unload",
            after_s: stop_after_s,
        }),
        Some(Ok(StopOutcome::Exited { .. } | StopOutcome::Killed { .. })) => Ok(()),
        Some(Ok(StopOutcome::Stuck { pid })) => Err(EngineError::Stuck { pid }),
        Some(Err(note)) => Err(EngineError::Failed {
            status: None,
            kind: "unload".to_string(),
            message: note,
        }),
    }
}

/// Send [`Command::Stop`] to the live owner thread and wait for its answer,
/// bounded by the stop ladder plus [`STOP_SLACK`]. `None` when the owner is
/// gone (nothing left to stop, it stops its child on its way out) or never
/// answered.
async fn request_stop(tx: &Sender<Command>, stop_bounds: StopBounds) -> Option<Result<StopOutcome, String>> {
    let (reply, answered) = oneshot::channel();
    // The channel is unbounded, so handing the command over is not a wait at
    // all: only the ladder's answer is awaited, under the ladder's bound.
    if tx.send(Command::Stop { reply }).is_err() {
        // The owner thread ended: it stopped the child on its way out.
        return None;
    }
    let ladder = stop_bounds.quit.unwrap_or(Duration::ZERO) + stop_bounds.term + stop_bounds.kill + STOP_SLACK;
    match tokio::time::timeout(ladder, answered).await {
        Ok(Ok(outcome)) => Some(outcome),
        // The owner died mid-ladder or never answered: the ladder's own
        // bound was spent, so nothing more is owed to the caller.
        Ok(Err(_)) | Err(_) => None,
    }
}

/// The one owner of a child process: the dedicated thread that forked it, the
/// sole holder of its [`Supervised`] handle, one of the writers of the state
/// that describes it (`Running` right after the fork, then `Exited`), and the
/// only thread that may signal it.
struct Owner {
    /// The commands for this child; disconnected means the backend is gone.
    rx: Receiver<Command>,
    /// Where the spawn answer goes: the pid tree, or the spawn error.
    reply: oneshot::Sender<Result<(u32, Vec<u32>), String>>,
    /// Where lifecycle states go.
    run: watch::Sender<RunState>,
    /// What to fork.
    request: SpawnRequest,
    /// The generation this process was started under.
    generation: Generation,
    /// The HTTP address to publish with the process.
    addr: SocketAddr,
    /// The launch fingerprint to publish with the process.
    fingerprint: String,
    /// The deadlines this child runs on.
    bounds: LifeBounds,
    /// The child's log file, for the death note.
    log_path: PathBuf,
}

impl Owner {
    /// Fork, report, then serve until the child is gone. Every step runs
    /// inline on this thread — `spawn`, `read_tree`, the `try_wait` reap tick
    /// and the stop ladder are all plain syscalls, and it is exactly this
    /// thread that the child's `PR_SET_PDEATHSIG` follows, so it lives as
    /// long as the child must. The thread ends only after its child was
    /// reaped or stopped.
    fn run(self) {
        let Owner {
            rx,
            reply,
            run,
            request,
            generation,
            addr,
            fingerprint,
            bounds,
            log_path,
        } = self;
        let mut child = match spawn(&request) {
            Ok(child) => child,
            Err(e) => {
                // No process ever existed: (C) the state goes Down, and the
                // error is the start's `Start`.
                run.send(RunState::Down).ok();
                let _ = reply.send(Err(format!("the engine did not start: {e}")));
                return;
            }
        };
        let pid = child.pid();
        // The engine's tree marker: at its end the sweep ends the orphans its
        // tree left reparented to this server (the engine-tree reaper).
        let marker = child.marker().to_string();
        // The tree: the engine plus the children it forked (an engine's own
        // worker/sidecar processes), so the report covers them and the ladder
        // signals the whole group. A tree that cannot be read reports the
        // engine's own pid alone.
        let pids = read_tree(pid).unwrap_or_else(|_| vec![pid]);
        // The owner is the writer of this process's `Running` — published
        // before the answer below, so a child that died at once is already
        // `Exited` by the time `start` resumes, and can never be covered
        // back over.
        run.send(RunState::Running {
            pid,
            pids: pids.clone(),
            generation,
            addr,
            ready_since: None,
            last_ready: None,
            fingerprint,
        })
        .ok();
        let _ = reply.send(Ok((pid, pids)));
        loop {
            // The 100 ms receive timeout doubles as the reap tick: a process
            // that died on its own is noticed within it, and the poll is a
            // `try_wait`, so it costs nothing while the child runs.
            match rx.recv_timeout(REAP_POLL) {
                Ok(Command::Stop { reply: answer }) => {
                    let outcome = stop_owned(&mut child, pid, generation, &bounds, &log_path, &run);
                    let ended = matches!(outcome, Ok(StopOutcome::Exited { .. } | StopOutcome::Killed { .. }));
                    let _ = answer.send(match &outcome {
                        Ok(outcome) => Ok(outcome.clone()),
                        Err(note) => Err(note.clone()),
                    });
                    if ended {
                        let _ = sweep(&Scope::Engine(marker.clone()));
                        return;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    let note = match child.reap() {
                        Ok(Some(status)) => Some(death_note_of(&log_path, &ExitSummary::of(&status))),
                        Ok(None) => None,
                        Err(e) => Some(format!("the engine could not be waited for: {e}")),
                    };
                    if let Some(note) = note {
                        // Ended on its own: the death note is this backend's
                        // to give.
                        run.send(RunState::Exited {
                            exit: Exit { pid, generation, note },
                            by_request: false,
                        })
                        .ok();
                        let _ = sweep(&Scope::Engine(marker.clone()));
                        return;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    // The backend is gone: leave nothing running behind it.
                    // A `std` thread is immune to the runtime's shutdown —
                    // this is the path that makes the drop clean.
                    let _ = stop_owned(&mut child, pid, generation, &bounds, &log_path, &run);
                    let _ = sweep(&Scope::Engine(marker.clone()));
                    return;
                }
            }
        }
    }
}

/// Run the stop ladder inline on the owner thread, publish `Exited`
/// (`by_request: true`) when the child ended, and answer how it ended. A
/// child that survives the ladder (`Stuck`) keeps its `Running` state: the
/// replica still owns the process, and `death_note` stays `None`.
fn stop_owned(
    child: &mut Supervised,
    pid: u32,
    generation: Generation,
    bounds: &LifeBounds,
    log_path: &Path,
    run: &watch::Sender<RunState>,
) -> Result<StopOutcome, String> {
    let outcome = stop(child, &bounds.stop).map_err(|e| format!("stopping the engine failed: {e}"))?;
    match &outcome {
        StopOutcome::Exited { status } | StopOutcome::Killed { status } => {
            run.send(RunState::Exited {
                exit: Exit {
                    pid,
                    generation,
                    note: death_note_of(log_path, status),
                },
                by_request: true,
            })
            .ok();
        }
        // Still running (the ladder ran out) or no note belongs to it.
        StopOutcome::Stuck { .. } => {}
    }
    Ok(outcome)
}

/// The stable launch fingerprint: the rendered argv, then the rendered env in
/// the profile's own order, then the working directory the profile names (the
/// child inherits the router's cwd when it names none — [`SpawnRequest`]'s
/// `cwd`, LB4). The same profile and spec always render the same text,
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
    /// Start the engine: atomically claim this backend (`Starting`), refuse a
    /// second process, a concurrent start and a reused generation, pick the
    /// port the router did not name and render the profile's argv/env from it
    /// ([`Self::plan_launch`]), hand the launch to a dedicated owner thread
    /// (the one that forks), report the pid tree, and poll the profile's
    /// health endpoint until the engine says ready. A future dropped after the
    /// fork stops its child; the failed
    /// start's state is `Exited` when a process ended and `Down` when none
    /// ever existed.
    fn start(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        on_spawn: SpawnReport,
    ) -> impl Future<Output = EngineResult<Ready>> + Send {
        self.start_engine(spec, generation, on_spawn)
    }

    /// End the engine and release its GPU/RAM, keeping the launch config:
    /// the stop ladder, `Stuck` when the child survives it, `TimedOut` when
    /// the end's outcome stayed unknown, `Failed` when the ladder could not
    /// run.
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

    /// Resolves once a process this backend ran is gone: its pid, its
    /// generation and the death note. Each end is reported ONCE — a call
    /// armed before a restart ignores the old process's `Exited` and waits
    /// for the next process's. The one unbounded wait by design.
    fn exited(&self) -> impl Future<Output = Exit> + Send {
        self.exited_engine()
    }

    /// One request's generation: the lease is checked here (one of another
    /// generation than the running process is `Died`), then the request is
    /// forwarded to the child's own HTTP port by
    /// [`stream::forward`](super::stream::forward) on a task of its own.
    /// Dropping the returned stream cancels: the closed producer raises the
    /// cancel the forwarder polls between frames, and the connection to the
    /// engine goes with the task.
    fn generate(
        &self,
        lease: crate::generate::Lease,
        request: crate::generate::GenRequest,
    ) -> impl Future<Output = EngineResult<crate::generate::GenStream>> + Send {
        // The checks below run no await, so the answer is ready at once: the
        // wait for the stream's first event belongs to the returned stream.
        std::future::ready(self.generate_engine(lease, request))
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

    /// Sleep (run b): the RAM check first (an empty measurement: the generic
    /// engine reports no RAM figure), then the profile's sleep call, bounded
    /// by [`LifeBounds::stall`] because `mode=wait` sleeps only once the
    /// running requests are done. A profile without a sleep answers
    /// [`EngineError::Unsupported`] (`can_sleep` is false for it).
    fn sleep(&self, fits: ParkCheck) -> impl Future<Output = EngineResult<ParkOutcome>> + Send {
        self.sleep_engine(fits)
    }

    /// Wake an engine put to sleep by [`Backend::sleep`] (run b): the
    /// profile's wake call bounded by [`LifeBounds::first_token`] (the
    /// weights reload); a refusal while the process lives is the probe's own
    /// `Failed` — never `WakeBlocked`, which only a VRAM-room refusal gives
    /// — and a process that died mid-wake is `Died` with its death note.
    fn wake_from_sleep(&self) -> impl Future<Output = EngineResult<()>> + Send {
        self.wake_from_sleep_engine()
    }

    /// The engine's slot table (run b): one bounded `/slots` read of the
    /// running child; `Died` for a state with no process,
    /// [`EngineError::Unsupported`] for a profile without the endpoint.
    fn slots(&self) -> impl Future<Output = EngineResult<Vec<SlotRow>>> + Send {
        self.slots_engine()
    }

    /// The engine's counters (run b): one bounded `/metrics` read of the
    /// running child, with the same `Died`/`Unsupported` answers as
    /// [`Backend::slots`].
    fn metrics(&self) -> impl Future<Output = EngineResult<Metrics>> + Send {
        self.metrics_engine()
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

    /// Why the process last ended — and only if it ever died ON ITS OWN
    /// (the trait's words): an end the adapter asked for (`unload`, `evict`,
    /// a cancelled or timed-out start, the backend's drop) keeps the note in
    /// the `Exited` state for `exited()` to report but answers `None` here.
    fn death_note(&self) -> Option<String> {
        match self.state() {
            RunState::Exited {
                exit,
                by_request: false,
            } => Some(exit.note),
            RunState::Exited { by_request: true, .. }
            | RunState::Down
            | RunState::Running { .. }
            | RunState::Starting { .. } => None,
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

    /// The launch configuration: argv + env + cwd rendered with the last
    /// start's spec's OWN port (`Self::plan_launch`, so `{port}` of a portless
    /// spec is 0 here even when the child runs on a picked one — stable for
    /// the same profile and spec, kept across the child's end). Before any
    /// start the model is not known yet — it arrives with the spec — so this
    /// answers the profile name alone.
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

/// The owner thread's report that its child ended, waited for at most
/// [`DEATH_WAIT`] on the run-state watch receiver (the owner reaps on a
/// [`REAP_POLL`] tick, so a death that is already written is published within
/// one tick). `None` when the window ran out with the process still `Running`
/// — the child lives and the caller reports the call's own error.
/// [`OpenAiChildBackend`]'s reap window as a free function over a `subscribe`
/// clone, so the spawned generate task can wait on it without `&self`.
async fn exit_within_reap_window(states: &mut watch::Receiver<RunState>) -> Option<Exit> {
    let published = tokio::time::timeout(DEATH_WAIT, states.wait_for(|s| matches!(s, RunState::Exited { .. })))
        .await
        .is_ok_and(|seen| seen.is_ok());
    if !published {
        return None;
    }
    // Cloned out first: the borrow must not outlive the local it is read
    // from, and nothing here may hold one across an await.
    let state = states.borrow_and_update().clone();
    match state {
        RunState::Exited { exit, .. } => Some(exit),
        RunState::Down | RunState::Starting { .. } | RunState::Running { .. } => None,
    }
}

/// A data-plane error as the adapter's own answer: the error while the
/// process lives, `Died` with the death note once the owner thread has
/// published the child's end — including the end it publishes within
/// [`DEATH_WAIT`] after the call failed — so a process that died DURING the
/// call is reported as the death that caused the error and not as the
/// transport error itself (basalt @ 0db0a4faa serve/handler.py 876-877:
/// `EngineDied` answers 503 with the restart hint). [`OpenAiChildBackend::probe_error_or_death`]
/// runs this on the backend's own run state; the spawned generate task runs
/// it on the `subscribe` clone it took before the spawn, as the stream
/// client's death map ([`super::stream::forward_with_death`]).
async fn error_or_death(mut states: watch::Receiver<RunState>, e: EngineError) -> EngineError {
    // Cloned out first: no watch borrow may reach the awaits below.
    match states.borrow_and_update().clone() {
        RunState::Exited { exit, .. } => return EngineError::Died { note: exit.note },
        RunState::Down | RunState::Starting { .. } => {
            return EngineError::Died {
                note: "not running".to_string(),
            };
        }
        RunState::Running { .. } => {}
    }
    if OpenAiChildBackend::error_may_mean_death(&e) {
        if let Some(exit) = exit_within_reap_window(&mut states).await {
            return EngineError::Died { note: exit.note };
        }
    }
    e
}

#[cfg(test)]
mod tests {
    use super::*;
    use flowtilla_config::profile::parse_profiles;
    use serde_json::json;

    /// The LB5 profile: a child whose argv needs `--alias {alias}` — the shape
    /// `llama-server` launches with (`--alias NAME`), and the one the real-GPU
    /// smoke hit. Built by the one parser the built-ins go through, so the
    /// placeholders are the config's own and not a hand-written struct's.
    fn alias_profile() -> EngineProfile {
        let section = json!([{
            "name": "aliaschild",
            "argv": ["llama-server", "--model", "{model_path}", "--alias", "{alias}", "--port", "{port}"],
            "env": [],
            "health": {"path": "/health", "loading_status": [], "ready_status": 200},
            "stop": "signals",
            "caps": {"tools": false, "grammar": false, "logprobs": false, "vision": false,
                     "prompt_cache": false, "multi_card": "one"}
        }]);
        let Ok(profiles) = parse_profiles("profiles", &section) else {
            panic!("the test profile parses");
        };
        match profiles.into_values().next() {
            Some(profile) => profile,
            None => panic!("the test profile carries the one profile it wrote"),
        }
    }

    /// A backend for [`alias_profile`]. Its log home is never touched:
    /// [`OpenAiChildBackend::plan_launch`] renders and fingerprints only, the
    /// log file belongs to the fork this test never runs.
    fn alias_backend() -> OpenAiChildBackend {
        let log_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../logs/tmp/lb5-alias-unit");
        OpenAiChildBackend::new(alias_profile(), log_dir, "lb5-alias")
    }

    /// The plan of one launch, or the refusal's text: a test that cannot plan
    /// has nothing to compare, so the refusal is the failure.
    fn planned(backend: &OpenAiChildBackend, spec: &LaunchSpec) -> (Vec<String>, String) {
        match backend.plan_launch(spec) {
            Ok((argv, _env, _port, fingerprint)) => (argv, fingerprint),
            Err(note) => panic!("the launch plans: {note}"),
        }
    }

    /// The word that follows `--alias` in a rendered argv, `None` when the argv
    /// carries no such flag.
    fn alias_word(argv: &[String]) -> Option<&str> {
        argv.iter()
            .zip(argv.iter().skip(1))
            .find(|(flag, _)| *flag == "--alias")
            .map(|(_, value)| value.as_str())
    }

    /// The launch every alias test renders: one model, one pack, one explicit
    /// port (a picked port would differ between two calls and blur what is
    /// under test here), no alias.
    fn alias_spec() -> LaunchSpec {
        LaunchSpec::new("m", "/m/x.gguf").with_port(Some(18123))
    }

    /// (a) A profile whose argv carries `--alias {alias}` launches when the
    /// spec has no alias: the backend fills the alias where it fills the port,
    /// with the model's name.
    #[test]
    fn a_profile_needing_an_alias_renders_the_models_name() {
        let backend = alias_backend();
        let (argv, _fingerprint) = planned(&backend, &alias_spec());
        assert_eq!(
            alias_word(&argv),
            Some("m"),
            "the rendered argv carries the model's name where {{alias}} was: {argv:?}"
        );
    }

    /// (b) An explicit alias wins: the spec's own word is what the child is
    /// told to serve under, never the model's name.
    #[test]
    fn an_explicit_alias_wins_over_the_models_name() {
        let backend = alias_backend();
        let spec = alias_spec().with_alias(Some("served".to_string()));
        let (argv, _fingerprint) = planned(&backend, &spec);
        assert_eq!(
            alias_word(&argv),
            Some("served"),
            "the rendered argv carries the spec's alias: {argv:?}"
        );
    }

    /// (c) The default is the same launch: a spec with no alias and one whose
    /// alias IS the model's name fingerprint alike — two starts of one launch
    /// never split into two resident identities — while another alias is a
    /// different launch.
    #[test]
    fn the_alias_default_does_not_split_the_launch_identity() {
        let backend = alias_backend();
        let named = alias_spec().with_alias(Some("m".to_string()));
        let other = alias_spec().with_alias(Some("other".to_string()));
        let (_argv, plain) = planned(&backend, &alias_spec());
        let (_argv, as_name) = planned(&backend, &named);
        let (_argv, elsewhere) = planned(&backend, &other);
        assert_eq!(plain, as_name, "the default alias is the model's name, so one launch");
        assert_ne!(plain, elsewhere, "another alias is another launch");
    }

    /// The stamp arithmetic that used to run through a `u32` and broke past
    /// 71 min of uptime: a stamp taken at `born + 2 h` must still compare
    /// exactly. (The integration suite cannot wait 2 h, so the pure gap
    /// function carries the proof.)
    #[test]
    fn a_ready_stamp_past_u32_micros_still_compares_exact() {
        let two_hours = 2 * 60 * 60 * 1_000_000;
        assert!(two_hours > u64::from(u32::MAX));
        assert_eq!(ready_gap(two_hours, two_hours + 1_000), Duration::from_millis(1));
        assert_eq!(ready_gap(two_hours, two_hours), Duration::ZERO);
        // A stamp in the future can never underflow into a huge gap.
        assert_eq!(ready_gap(two_hours + 5_000, two_hours), Duration::ZERO);
    }

    /// `unload`'s outcome mapping (F), incl. the `Stuck` end no real child
    /// can be made to reach (KILL is the ladder's last rung), so the mapping
    /// itself is what is tested here: an unknown outcome is a timeout, a
    /// refused ladder is `Failed`/`unload`, a survivor is `Stuck`.
    #[test]
    fn unload_outcomes_map_to_their_own_errors() {
        match end_outcome_to_result(None, 7) {
            Err(EngineError::TimedOut { op, after_s }) => {
                assert_eq!(op, "unload");
                assert_eq!(after_s, 7);
            }
            other => panic!("an unknown stop outcome is a timed-out unload, got {other:?}"),
        }
        let stuck = end_outcome_to_result(Some(Ok(StopOutcome::Stuck { pid: 4242 })), 7);
        assert!(matches!(stuck, Err(EngineError::Stuck { pid }) if pid == 4242));
        let refused = end_outcome_to_result(Some(Err("the ladder was refused".to_string())), 7);
        match refused {
            Err(EngineError::Failed { status, kind, message }) => {
                assert_eq!(status, None);
                assert_eq!(kind, "unload");
                assert_eq!(message, "the ladder was refused");
            }
            other => panic!("a refused ladder is Failed, got {other:?}"),
        }
        let ended = end_outcome_to_result(
            Some(Ok(StopOutcome::Killed {
                status: ExitSummary {
                    code: None,
                    signal: Some(9),
                },
            })),
            7,
        );
        assert_eq!(ended, Ok(()));
    }
}
