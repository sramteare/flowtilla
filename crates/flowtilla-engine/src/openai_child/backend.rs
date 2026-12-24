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
use std::io::Write as _;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use tokio::sync::{oneshot, watch, Notify};

use flowtilla_config::profile::{EngineProfile, SleepCalls};

use crate::backend::{
    Backend, Exit, Forwarded, Generation, Health, LaunchSpec, Metrics, ParkCheck, ParkOutcome, Parked, Ready,
    SaveTotals, SlotRow, SpawnReport, Spawned,
};
use crate::capabilities::Capabilities;
use crate::outcome::{EngineError, EngineResult};
use crate::process::exit::ExitSummary;
use crate::process::logs::death_note_of;
use crate::process::port::{is_address_in_use, is_reserved, pick_fresh_port, pick_port, port_is_ours};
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

/// The most children one start may launch (BP2 retry, plan §6 P1: "retry on
/// EADDRINUSE"): the first launch plus two relaunches on fresh ports. After
/// the third address-in-use death the start fails with [`EngineError::Start`]
/// naming every port tried — the retry is bounded, never endless.
const MAX_LAUNCHES: usize = 3;

/// Unique id of one `ctl` registration, so a stale owner can clear only its
/// own entry (see `clear_ctl`).
static NEXT_CTL_ID: AtomicU64 = AtomicU64::new(1);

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

/// What a readiness run ended on ([`OpenAiChildBackend::wait_until_ready`]):
/// the child ready (and the port proven ours, BP2), the child ended before
/// ready (its death note, and whether the end was one the adapter asked
/// for — only an end that was NOT asked for retries), or the ready deadline
/// (the child stopped, as today).
enum Readiness {
    /// Ready: the payload readiness hands to the caller.
    Ready(Ready),
    /// The child ended before ready: its exit, and `by_request` — an end the
    /// adapter asked for never retries (BP2).
    Ended {
        /// The ended process: pid, generation and death note.
        exit: Exit,
        /// True when this adapter ended it on request.
        by_request: bool,
    },
    /// The ready deadline ran out: the caller answers `TimedOut`, as today.
    TimedOut,
}

/// One launch attempt's end, reported by its owner thread to the start loop
/// instead of the public `RunState` stream: an address-in-use death that a
/// retry replaces must never reach `Backend::exited` for a same-generation
/// watcher (`flowtilla-router` arms one per load).
#[derive(Debug, Clone)]
struct AttemptEnd {
    /// The ended attempt: pid, generation and death note.
    exit: Exit,
    /// True when this adapter ended it on request.
    by_request: bool,
}

/// A test seam (BP2 M2): pauses a retry after its re-claim and before its next
/// spawn, so a test can call `unload` deterministically in that gap.
#[doc(hidden)]
pub struct RetryGap {
    /// Signalled when the retry reaches the gap.
    reached: Notify,
    /// Signalled by the test when the gap may close.
    release: Notify,
}

impl RetryGap {
    /// A fresh, open gap.
    #[must_use]
    pub fn new() -> Self {
        Self {
            reached: Notify::new(),
            release: Notify::new(),
        }
    }

    /// Resolves once a retry has re-claimed and reached the gap.
    pub async fn reached(&self) {
        self.reached.notified().await;
    }

    /// Lets the retry continue past the gap.
    pub fn release(&self) {
        self.release.notify_one();
    }
}

impl Default for RetryGap {
    fn default() -> Self {
        Self::new()
    }
}

/// The claimed backend and planned first launch from
/// [`OpenAiChildBackend::claim_and_plan`].
struct StartPlan {
    /// The state a failed start restores (the claim's prior).
    prior: RunState,
    /// The stop epoch when this start claimed.
    stops_seen: u64,
    /// The first launch's rendered argv.
    argv: Vec<String>,
    /// The first launch's rendered env.
    env: Vec<(String, String)>,
    /// The first launch's port.
    port: u16,
    /// The stable launch fingerprint.
    fingerprint: String,
    save_identity: String,
}

type StartParts = (RunState, u64, Vec<String>, Vec<(String, String)>, u16, String, String);

impl StartPlan {
    fn into_parts(self) -> StartParts {
        (
            self.prior,
            self.stops_seen,
            self.argv,
            self.env,
            self.port,
            self.fingerprint,
            self.save_identity,
        )
    }
}

struct AtomicReset<'a>(&'a AtomicBool);

impl Drop for AtomicReset<'_> {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// The internal attempt-end channel and the promotion flag of one launch.
struct AttemptWatch {
    /// Reports the attempt's end before readiness promotes the launch.
    attempt: watch::Sender<Option<AttemptEnd>>,
    /// True once readiness has been accepted: later deaths are public.
    promoted: Arc<AtomicBool>,
}

type ReadinessLaunch<'a> = (&'a [u32], &'a str);

/// BP2's retry state (plan §6 P1): whether the port is the adapter's own
/// choice, how many launches this start has made, and the ports it tried —
/// what [`OpenAiChildBackend::relaunch_or_end`] reads. The last
/// address-in-use error names every port tried.
struct RetryState {
    /// True when the port was PICKED (the adapter's own choice): only a
    /// picked port is given up and relaunched on a fresh one; a fixed
    /// `spec.port` is the router's and fails exactly as before.
    picked: bool,
    /// The launches this start has made, counted as they happen.
    launches: usize,
    /// The ports tried, in order.
    tried: Vec<u16>,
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
/// The `ctl` watch: the current child's command sender plus its unique
/// registration id, so a stale owner clears only its own entry.
type CtlWatch = watch::Sender<Option<(Sender<Command>, u64)>>;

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
    ctl: Arc<CtlWatch>,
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
    /// Counts `stop_engine` calls, so a start relaunching after an
    /// address-in-use death can tell an unload or evict happened in the gap
    /// (BP2 M1).
    stops: AtomicU64,
    restoring: AtomicBool,
    saving: AtomicBool,
    no_save_logged: AtomicBool,
    /// Bounds a test shrank; `None` runs on the production constants.
    bounds: LifeBounds,
    /// A test-only pause between a retry's re-claim and its next spawn (BP2 M2).
    retry_gap: Option<Arc<RetryGap>>,
    save_totals: watch::Sender<SaveTotals>,
    /// The receiver of `run`, kept so the channel stays writable: a `tokio`
    /// watch fails every `send`, `borrow` and `subscribe` the moment its last
    /// receiver is gone, and this backend is the only reader its channels ever
    /// have. Held, never read — reads go through `run` (`state`, `exited`).
    _run_seen: watch::Receiver<RunState>,
    /// The receiver of `ctl`, held for the same reason as `_run_seen`.
    _ctl_seen: watch::Receiver<Option<(Sender<Command>, u64)>>,
    /// The receiver of `launch`, held for the same reason as `_run_seen`.
    _launch_seen: watch::Receiver<Option<Launch>>,
}

/// What a launch left behind: the fingerprint that identifies it and the
/// weights file it was told to load.
#[derive(Debug, Clone)]
struct Launch {
    /// The rendered argv + env + cwd of the launch.
    fingerprint: String,
    save_identity: String,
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
type LaunchPlan = Result<(Vec<String>, Vec<(String, String)>, u16, String, String), String>;

/// The rendered argv/env of a RELAUNCH on a fresh port (BP2 retry):
/// [`OpenAiChildBackend::render_relaunch`]'s answer — the `LaunchPlan`'s
/// render half, without the port and the fingerprint — kept out of its
/// signature for clarity.
type RelaunchRender = Result<(Vec<String>, Vec<(String, String)>), String>;

/// The answer of BP2's retry decision
/// ([`OpenAiChildBackend::relaunch_or_end`]): the relaunch's fresh port and
/// render, or the error the start ends with.
type RelaunchAnswer = Result<(u16, Vec<String>, Vec<(String, String)>), EngineError>;

impl OpenAiChildBackend {
    /// A backend for `profile`, logging to `<log_dir>/<log_name>.log`. It
    /// holds no process until [`Backend::start`] spawns one.
    #[must_use]
    pub fn new(profile: EngineProfile, log_dir: PathBuf, log_name: impl Into<String>) -> Self {
        let (run, keep_run) = watch::channel(RunState::Down);
        let (ctl, keep_ctl) = watch::channel(None);
        let ctl = Arc::new(ctl);
        let (launch, keep_launch) = watch::channel(None);
        let (save_totals, _) = watch::channel(SaveTotals::default());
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
            stops: AtomicU64::new(0),
            restoring: AtomicBool::new(false),
            saving: AtomicBool::new(false),
            no_save_logged: AtomicBool::new(false),
            bounds: LifeBounds::production(),
            retry_gap: None,
            save_totals,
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

    /// Pause a retry in the gap after its re-claim and before its next spawn
    /// (BP2 M2's deterministic stop test seam). Production never sets it.
    #[doc(hidden)]
    #[must_use]
    pub fn with_retry_gap(mut self, gap: Arc<RetryGap>) -> Self {
        self.retry_gap = Some(gap);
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

    fn save_dir(&self) -> PathBuf {
        self.log_dir.join("slot-saves").join(&self.log_name)
    }

    #[must_use]
    pub fn save_totals(&self) -> SaveTotals {
        *self.save_totals.borrow()
    }

    #[doc(hidden)]
    #[must_use]
    pub fn save_identity(&self) -> Option<String> {
        self.launch.borrow().as_ref().map(|launch| launch.save_identity.clone())
    }

    fn log_line(&self, line: &str) {
        let line = format!("{line}\n");
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.log_path())
        {
            let _ = file.write_all(line.as_bytes());
        }
    }

    fn create_save_dir(&self) -> EngineResult<()> {
        if self.profile.save.is_none() {
            return Ok(());
        }
        let dir = self.save_dir();
        std::fs::create_dir_all(&dir)
            .map_err(|e| EngineError::Start(format!("cannot create the save folder {}: {e}", dir.display())))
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
            RunState::Running { .. } | RunState::Starting { .. } => {
                self.ctl.borrow().as_ref().map(|(tx, _)| tx.clone())
            }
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
    /// identities ([`fingerprint_of`], [`Backend::launch_fingerprint`]). The
    /// EADDRINUSE retry (BP2, plan §6 P1) does NOT call this: a relaunch
    /// re-renders with [`Self::render_relaunch`] on a fresh port under the
    /// same generation, keeping this call's fingerprint — the identity of
    /// the launch, never of one port. A picked port taken between the pick
    /// and the child's bind is given up and relaunched on a fresh one
    /// (`start_engine`), not failed.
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
            .with_alias(Some(spec.alias.clone().unwrap_or_else(|| spec.model.clone())))
            .with_save_dir(Some(self.save_dir().to_string_lossy().into_owned()));
        let argv = render_argv(&self.profile, &planned)?;
        let env = render_env(&self.profile, &planned)?;
        let named = spec
            .clone()
            .with_port(Some(spec.port.unwrap_or(0)))
            .with_alias(Some(spec.alias.clone().unwrap_or_else(|| spec.model.clone())))
            .with_save_dir(Some(self.save_dir().to_string_lossy().into_owned()));
        let fingerprint = fingerprint_of(
            &render_argv(&self.profile, &named)?,
            &render_env(&self.profile, &named)?,
            launch_cwd(&self.profile).as_deref(),
        );
        let save_spec = named
            .clone()
            .with_cards(vec![0])
            .with_shares(Vec::new())
            .with_free_vram_mib(Vec::new());
        let save_identity = fingerprint_of(
            &render_argv(&self.profile, &save_spec)?,
            &render_env(&self.profile, &save_spec)?,
            launch_cwd(&self.profile).as_deref(),
        );
        Ok((argv, env, port, fingerprint, save_identity))
    }

    /// Claim the backend and plan the launch: the atomic claim (before any
    /// await), the generation check, the rendered launch (`plan_launch`) and
    /// the stop count the retry re-claim compares against.
    fn claim_and_plan(&self, spec: &LaunchSpec, generation: Generation) -> Result<StartPlan, EngineError> {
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
        // BP2 M1: the stop count the re-claim compares against — a
        // `stop_engine` since this load means the gap was taken.
        let stops_seen = self.stops.load(Ordering::SeqCst);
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
        let (argv, env, port, fingerprint, save_identity) = match self.plan_launch(spec) {
            Ok(plan) => plan,
            Err(note) => {
                self.run.send(prior).ok();
                return Err(EngineError::Start(note));
            }
        };
        Ok(StartPlan {
            prior,
            stops_seen,
            argv,
            env,
            port,
            fingerprint,
            save_identity,
        })
    }

    async fn restore_ready(&self, addr: SocketAddr, save_identity: &str) {
        if let (Some(save), Some(slots)) = (self.profile.save.as_ref(), self.profile.slots.as_ref()) {
            if self
                .restoring
                .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
                .is_err()
            {
                return;
            }
            let _restoring = AtomicReset(&self.restoring);
            if self.saving.load(Ordering::SeqCst) {
                return;
            }
            let outcome = super::save::restore_slots(
                addr,
                save,
                slots,
                &self.save_dir(),
                &super::save::file_prefix(save_identity),
                self.bounds.probe,
            )
            .await;
            if let Some(line) = super::save::restore_line(&outcome) {
                self.log_line(&line);
            }
        }
    }

    /// The body of [`Backend::start`]: the owner thread that forks, the pid
    /// report and the readiness poll.
    ///
    /// BP2's retry lives here (plan §6 P1: "retry on EADDRINUSE"): a launch
    /// on a PICKED port that dies address-in-use before ready is given up
    /// and relaunched on a fresh port under the SAME generation — at most
    /// [`MAX_LAUNCHES`] launches in all, `on_spawn` reported again for the
    /// relaunch, the fingerprint and the served name the ones computed once.
    /// A fixed `spec.port`, any other death, a timeout and a stop/drop of
    /// the start fail exactly as before.
    async fn start_engine(
        &self,
        spec: &LaunchSpec,
        generation: Generation,
        mut on_spawn: SpawnReport,
    ) -> EngineResult<Ready> {
        let (prior, stops_seen, argv, env, port, fingerprint, save_identity) =
            self.claim_and_plan(spec, generation)?.into_parts();
        if let Err(error) = self.create_save_dir() {
            self.run.send(prior.clone()).ok();
            return Err(error);
        }
        // BP2's retry (plan §6 P1: "retry on EADDRINUSE"): only a PICKED
        // port is the adapter's own choice, and only a picked port may be
        // given up when the child dies address-in-use — a fixed `spec.port`
        // is the router's, and it fails exactly as before.
        let mut retry = RetryState {
            picked: spec.port.is_none(),
            launches: 0,
            tried: vec![port],
        };
        // The render of the CURRENT launch: each launch consumes it, a retry
        // replaces it before the next one.
        let mut render = (argv, env);
        let mut current_port = port;
        // The launch record goes in once, after the first child exists (as
        // before): the fingerprint and the served name are the ones computed
        // once — they render from the spec's OWN port, not the picked one
        // (`plan_launch`) — and a retry never changes them.
        let mut launch_recorded = false;
        // (M2) ONE ready deadline for the WHOLE start, computed before the
        // loop: the relaunches of a picked port run against this deadline
        // too — they never restart the clock, so one start waits
        // `bounds.ready` in all and never three times over. The `TimedOut`
        // the start answers still names `bounds.ready`.
        let deadline = tokio::time::Instant::now() + self.bounds.ready;
        // The last attempt's end, kept while a relaunch is about to spawn so a
        // stop in the re-claim gap has the final `Exited` it must publish.
        let mut last_end: Option<AttemptEnd> = None;
        loop {
            if retry.launches > 0 {
                if let Some(gap) = &self.retry_gap {
                    gap.reached.notify_one();
                    gap.release.notified().await;
                }
            }
            // BP2 M2: a stop/unload before this launch spawns cancels the
            // relaunch deterministically — no child is forked after it.
            if let Some(error) = self.stopped_before_spawn(&mut last_end, current_port, &prior, stops_seen) {
                return Err(error);
            }
            if retry.launches > 0 {
                self.log_relaunch(&retry.tried);
            }
            retry.launches += 1;
            let (argv, env) = render;
            // The child is probed on the loopback: the profiles all bind `--host`
            // there (LB1), and `pick_port` binds the same address it hands back.
            let addr = SocketAddr::from(([127, 0, 0, 1], current_port));
            let request = self.launch_request(argv, env);
            let promoted = Arc::new(AtomicBool::new(false));
            let (attempt_tx, attempt_rx) = watch::channel(None);
            // One launch: the owner thread that forks it, and the answer the
            // fork reports. The failure paths clean up exactly as the start's
            // own did (the `ctl` sender back to none and the state back to
            // `prior` for a thread that never started; `Down` for a reply that
            // never came or an owner that died) and answer the start's error.
            let watch = AttemptWatch {
                attempt: attempt_tx,
                promoted: Arc::clone(&promoted),
            };
            let (pids, tx) = self
                .spawn_child(generation, addr, request, fingerprint.as_str(), &prior, watch)
                .await?;
            // (M1) From here on the child EXISTS and the thread owns it. If this
            // future is dropped before readiness succeeds, the guard ends the
            // child through the owner thread (fire and forget): a dropped start
            // never leaves a child behind, and a `std` thread is never cancelled
            // by a runtime shutdown. The guard points at THIS launch's child: a
            // relaunch disarms this one (its child is dead and reaped) and the
            // next iteration raises a fresh one for the live child.
            let mut guard = StopOnDrop { tx, armed: true };
            if self.stops.load(Ordering::SeqCst) != stops_seen {
                guard.armed = false;
                let _ = request_stop(&guard.tx, self.bounds.stop).await;
                return Err(EngineError::Start(format!(
                    "the start was stopped before it became ready on port {current_port}"
                )));
            }
            self.record_launch(spec, fingerprint.as_str(), &save_identity, &mut launch_recorded);
            // The pid tree is reported for EVERY launch, the relaunches
            // included (BP2): `SpawnReport` is `FnMut` for exactly this — the
            // router's registry replaces a same-generation tree
            // (`flowtilla-router` `registry::on_spawned`), and the LAST call
            // names the tree the replica owns.
            on_spawn(Spawned {
                pids: pids.clone(),
                generation,
            });
            let readiness = self.wait_until_ready(
                addr,
                (&pids, &save_identity),
                &mut guard,
                deadline,
                attempt_rx,
                promoted,
            );
            match readiness.await {
                Readiness::Ready(ready) => {
                    if self.stops.load(Ordering::SeqCst) != stops_seen {
                        let _ = request_stop(&guard.tx, self.bounds.stop).await;
                        return Err(EngineError::Start(format!(
                            "the start was stopped before it became ready on port {current_port}"
                        )));
                    }
                    return Ok(ready);
                }
                Readiness::Ended { exit, by_request } => {
                    let end = AttemptEnd { exit, by_request };
                    match self.decide_relaunch(spec, &end, current_port, &retry, generation, stops_seen) {
                        Ok((next, argv, env)) => {
                            render = (argv, env);
                            retry.tried.push(next);
                            current_port = next;
                            guard.armed = false;
                            last_end = Some(end);
                        }
                        Err(error) => {
                            guard.armed = false;
                            return Err(error);
                        }
                    }
                }
                Readiness::TimedOut => {
                    return Err(EngineError::TimedOut {
                        op: "start",
                        after_s: whole_secs(self.bounds.ready),
                    });
                }
            }
        }
    }

    /// Record the launch once, after its first child exists: the fingerprint
    /// and served name render from the spec, never the picked port.
    fn record_launch(&self, spec: &LaunchSpec, fingerprint: &str, save_identity: &str, recorded: &mut bool) {
        if *recorded {
            return;
        }
        self.launch
            .send(Some(Launch {
                fingerprint: fingerprint.to_string(),
                save_identity: save_identity.to_string(),
                model_path: PathBuf::from(spec.model_path.as_str()),
                served: spec.alias.clone().unwrap_or_else(|| spec.model.clone()),
            }))
            .ok();
        *recorded = true;
    }

    /// Write the one retry log line for `tried`'s last step (the port given up
    /// and its fresh replacement) only when the relaunch is actually spawning.
    fn log_relaunch(&self, tried: &[u16]) {
        if let [.., given_up, next] = tried {
            log_retry(&self.log_path(), *given_up, *next);
        }
    }

    /// Cancel before a launch spawns when `stop_engine` ran since this start
    /// claimed: publish the prior attempt's `Exited` (or restore `prior` on the
    /// first launch) and answer the start's error.
    fn stopped_before_spawn(
        &self,
        last_end: &mut Option<AttemptEnd>,
        current_port: u16,
        prior: &RunState,
        stops_seen: u64,
    ) -> Option<EngineError> {
        if self.stops.load(Ordering::SeqCst) == stops_seen {
            return None;
        }
        if let Some(end) = last_end.take() {
            self.publish_exit(end.exit, end.by_request);
            return Some(EngineError::Start(format!(
                "the child died address-in-use on port {current_port}, but the engine was stopped before relaunching"
            )));
        }
        self.run.send(prior.clone()).ok();
        Some(EngineError::Start(
            "the start was stopped before the child was spawned".to_string(),
        ))
    }

    /// BP2's retry decision and atomic re-claim for a child that ended before
    /// ready: a picked-port address-in-use death (not by request) re-claims
    /// `Starting` while the state is still this start's own and no stop came
    /// through, and answers the relaunch's port and render; every other end
    /// publishes the final `Exited` and answers the start's error.
    fn decide_relaunch(
        &self,
        spec: &LaunchSpec,
        end: &AttemptEnd,
        current_port: u16,
        retry: &RetryState,
        generation: Generation,
        stops_seen: u64,
    ) -> RelaunchAnswer {
        match self.relaunch_or_end(spec, &end.exit.note, end.by_request, current_port, retry) {
            Ok((next, argv, env)) => {
                // BP2 M1: the claim is re-taken ATOMICALLY before the next
                // launch. The dead child's owner cleared `ctl` and reported its
                // end internally; in that gap an unload, an evict or a second
                // start can take the backend: the relaunch proceeds only while
                // the state is still the `Running`/`Exited` THIS start's child
                // and no `stop_engine` came through since this start claimed.
                if !self
                    .run
                    .send_if_modified(|s| reclaim(s, generation, self.stops.load(Ordering::SeqCst) != stops_seen))
                {
                    // No `ctl` clear here: the dead owner already cleared its
                    // own registration by id. A bare clear would wipe a newer
                    // owner's registration if a restart registered in the gap.
                    self.finish_cancelled_attempt(&end.exit, end.by_request, generation);
                    return Err(EngineError::Start(format!(
                        "the child died address-in-use on port {current_port}, but the engine was stopped or taken while relaunching"
                    )));
                }
                Ok((next, argv, env))
            }
            Err(error) => {
                self.publish_exit(end.exit.clone(), end.by_request);
                Err(error)
            }
        }
    }

    /// Publish an attempt's `Exited` as the final public state unless the same
    /// process's end is already published (an explicit stop did so through the
    /// owner thread).
    fn publish_exit(&self, exit: Exit, by_request: bool) {
        if matches!(
            self.state(),
            RunState::Exited { exit: already, .. }
                if already.pid == exit.pid && already.generation == exit.generation
        ) {
            return;
        }
        self.run.send(RunState::Exited { exit, by_request }).ok();
    }

    /// End a cancelled relaunch attempt: publish its `Exited` only while the
    /// state is still this start's own (a new owner's state is left alone).
    fn finish_cancelled_attempt(&self, exit: &Exit, by_request: bool, generation: Generation) {
        let exit = exit.clone();
        self.run.send_if_modified(|state| {
            let own = matches!(
                state,
                RunState::Running { generation: held, .. }
                    | RunState::Starting { generation: held }
                    if *held == generation
            ) || matches!(
                state,
                RunState::Exited { exit: held, .. } if held.generation == generation
            );
            if !own || matches!(state, RunState::Exited { .. }) {
                return false;
            }
            *state = RunState::Exited { exit, by_request };
            true
        });
    }

    /// The [`SpawnRequest`] of one launch: the rendered argv/env, the log
    /// home, and the profile's working directory.
    fn launch_request(&self, argv: Vec<String>, env: Vec<(String, String)>) -> SpawnRequest {
        SpawnRequest {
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
        }
    }

    /// One launch of the start: the command channel, the `ctl` hand-over, the
    /// owner thread that forks, and the [`SPAWN_REPLY`] wait for the fork's
    /// answer. The failure paths clean up exactly as the start's own inline
    /// code did — the `ctl` sender back to none and the state back to `prior`
    /// for a thread that never started, `Down` for a reply that never came or
    /// an owner that died, the thread's own note for a fork that was refused —
    /// and answer the start's error. On success the child's pid tree and the
    /// command sender of its owner thread (the start's [`StopOnDrop`] guard
    /// holds it, so a dropped start stops THIS launch's child).
    async fn spawn_child(
        &self,
        generation: Generation,
        addr: SocketAddr,
        request: SpawnRequest,
        fingerprint: &str,
        prior: &RunState,
        watch: AttemptWatch,
    ) -> Result<(Vec<u32>, Sender<Command>), EngineError> {
        // Unbounded: `send` is then a non-blocking hand-off, so delivering a
        // Stop costs no await of its own — only the ladder's answer is waited
        // for, and bounded.
        let (tx, rx) = mpsc::channel::<Command>();
        let (reply_tx, reply_rx) = oneshot::channel::<Result<(u32, Vec<u32>), String>>();
        // The `ctl` sender always points at the CURRENT child: a relaunch
        // replaces it before its owner thread spawns, so a stop — or a
        // dropped start — reaches the live child, never a dead one.
        let ctl_id = NEXT_CTL_ID.fetch_add(1, Ordering::SeqCst);
        self.ctl.send(Some((tx.clone(), ctl_id))).ok();
        let owner = Owner {
            rx,
            reply: reply_tx,
            run: self.run.clone(),
            ctl: Arc::downgrade(&self.ctl),
            ctl_id,
            attempt: watch.attempt,
            promoted: watch.promoted,
            request,
            generation,
            addr,
            fingerprint: fingerprint.to_string(),
            bounds: self.bounds,
            log_path: self.log_path(),
        };
        if let Err(note) = Self::spawn_owner(format!("openai-child-{}", self.log_name), owner) {
            clear_ctl_sender(&self.ctl, ctl_id);
            self.run.send(prior.clone()).ok();
            return Err(EngineError::Start(note));
        }
        // The owner thread forks on its own thread (H2: `PR_SET_PDEATHSIG`
        // anchors to the thread that forked) and publishes the `Running`
        // state itself right after the fork, before answering here: the one
        // writer of `Running`/`Exited` for this generation is the thread
        // that owns the process, so a child that dies at once can never be
        // covered back over by `start` publishing its own `Running`.
        let pids = match tokio::time::timeout(SPAWN_REPLY, reply_rx).await {
            Err(_) => {
                // No answer inside [`SPAWN_REPLY`]: no pid is known, so the
                // state goes Down (C: `Exited` needs a pid to name). Stop is
                // still sent — if the thread forked after all, it owns the
                // child and ends it on this command.
                let (abandon, _gone) = oneshot::channel();
                let _ = tx.send(Command::Stop { reply: abandon });
                clear_ctl_sender(&self.ctl, ctl_id);
                self.run.send(RunState::Down).ok();
                return Err(EngineError::TimedOut {
                    op: "start",
                    after_s: whole_secs(SPAWN_REPLY),
                });
            }
            Ok(Err(_)) => {
                clear_ctl_sender(&self.ctl, ctl_id);
                self.run.send(RunState::Down).ok();
                return Err(EngineError::Start(
                    "the engine's owner thread died before it reported the spawn".to_string(),
                ));
            }
            Ok(Ok(Err(note))) => {
                // The thread published Down before answering: no process
                // ever existed (C: Down when no process existed).
                clear_ctl_sender(&self.ctl, ctl_id);
                return Err(EngineError::Start(note));
            }
            Ok(Ok(Ok((_pid, pids)))) => pids,
        };
        Ok((pids, tx))
    }

    /// BP2's retry decision on a child that ended before ready (plan §6 P1:
    /// "retry on EADDRINUSE"): only a PICKED port that the child died
    /// address-in-use on — and not an end the adapter asked for — is given up
    /// and relaunched on a FRESH port, under the SAME generation, at most
    /// [`MAX_LAUNCHES`] launches in all. Answers the relaunch's fresh port and
    /// render, or the error the start ends with: the last address-in-use death
    /// names every port tried, and every other end fails exactly as today.
    fn relaunch_or_end(
        &self,
        spec: &LaunchSpec,
        note: &str,
        by_request: bool,
        given_up: u16,
        retry: &RetryState,
    ) -> RelaunchAnswer {
        let address_in_use = retry.picked && !by_request && is_address_in_use(note);
        if address_in_use && retry.launches < MAX_LAUNCHES {
            // L2: a fresh port is one this start never TRIED — the kernel can
            // hand back a port already tried, so the pick re-picks while it
            // does, bounded; only then does the give-up path below answer.
            let next = match pick_fresh_port(&retry.tried, pick_port) {
                Ok(next) => next,
                Err(e) => {
                    return Err(EngineError::Start(format!(
                        "the child died address-in-use on port {given_up}; no fresh port could be picked: {e}"
                    )));
                }
            };
            let (argv, env) = self.render_relaunch(spec, next).map_err(EngineError::Start)?;
            return Ok((next, argv, env));
        }
        if address_in_use {
            // The last address-in-use death: the error names every port this
            // start tried.
            let ports = retry.tried.iter().map(u16::to_string).collect::<Vec<_>>().join(", ");
            return Err(EngineError::Start(format!(
                "the child died address-in-use on every port tried ({ports}); the last death: {note}"
            )));
        }
        // Every other end — a fixed port, another death text, a stop — fails
        // exactly as today.
        Err(EngineError::Start(note.to_string()))
    }

    /// The argv/env of a RELAUNCH on a fresh port (BP2): the render
    /// [`Self::plan_launch`] does for the first launch — the port the fresh
    /// one, the alias the same default — WITHOUT the fingerprint: the
    /// fingerprint and the served name stay the ones computed once (they
    /// render from the spec's OWN port, not the picked one, `plan_launch`),
    /// so a retry never re-renders them.
    fn render_relaunch(&self, spec: &LaunchSpec, port: u16) -> RelaunchRender {
        // The planned spec is `plan_launch`'s: the given port, the alias the
        // spec's own else the model's name.
        let planned = spec
            .clone()
            .with_port(Some(port))
            .with_alias(Some(spec.alias.clone().unwrap_or_else(|| spec.model.clone())));
        let argv = render_argv(&self.profile, &planned)?;
        let env = render_env(&self.profile, &planned)?;
        Ok((argv, env))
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
    ///
    /// BP2's owned readiness: a `Ready` probe is the child's only after the
    /// port is proven ours — the child still `Running`, and every LISTEN
    /// socket on the port held by the tree this start reported (`tree`,
    /// refreshed with [`read_tree`]). A stranger answering is not our
    /// readiness: the poll keeps going, and the ready deadline still ends it.
    /// `tree` is the pid list this launch reported through `on_spawn`. The
    /// check applies to every launch, picked or fixed: a fixed port held by a
    /// stranger is not ours either.
    ///
    /// (M2) The `deadline` is the ONE ready deadline [`Self::start_engine`]
    /// computed before its launch loop: the relaunches of a picked port run
    /// against it, they never restart the clock.
    async fn wait_until_ready(
        &self,
        addr: SocketAddr,
        launch: ReadinessLaunch<'_>,
        guard: &mut StopOnDrop,
        deadline: tokio::time::Instant,
        attempt_rx: watch::Receiver<Option<AttemptEnd>>,
        promoted: Arc<AtomicBool>,
    ) -> Readiness {
        let (tree, save_identity) = launch;
        let bounds = self.bounds;
        loop {
            let attempt = attempt_rx.borrow().clone();
            if let Some(end) = attempt {
                guard.armed = false;
                return Readiness::Ended {
                    exit: end.exit,
                    by_request: end.by_request,
                };
            }
            if let RunState::Exited { exit, by_request } = self.state() {
                guard.armed = false;
                return Readiness::Ended { exit, by_request };
            }
            match probe::health(addr, &self.profile.health, bounds.probe).await {
                Health::Ready => {
                    // (BP2) Owned readiness, BEFORE the hand-over and the
                    // `/slots` read: the child must still be `Running`, and
                    // every LISTEN socket on the port must be held by the tree
                    // this start reported through `on_spawn` — refreshed with
                    // the backend's process tree helper (`read_tree`,
                    // `crate::process::tree`, the same one the owner thread
                    // reads the spawn's tree with, so an engine's workers
                    // forked after the spawn's read count as ours). The check
                    // closes the window `pick_port` opens: the port is released
                    // before the child binds it, and a stranger that takes it
                    // in between must never answer for our readiness. Not ours:
                    // keep polling — the ready deadline still ends it.
                    let ours = matches!(self.state(), RunState::Running { .. })
                        && port_is_ours(addr.port(), &refreshed_tree(tree));
                    if ours {
                        // Promote BEFORE the `/slots` read: a death after this
                        // point belongs to the public final stream (the router
                        // watcher is armed for it). A death that got here before
                        // promotion stays internal; drop the receiver so any
                        // owner racing promotion falls back to the public
                        // `Exited`.
                        promoted.store(true, Ordering::SeqCst);
                        let pending = attempt_rx.borrow().clone();
                        drop(attempt_rx);
                        if let Some(end) = pending {
                            guard.armed = false;
                            return Readiness::Ended {
                                exit: end.exit,
                                by_request: end.by_request,
                            };
                        }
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
                        self.restore_ready(addr, save_identity).await;
                        // (M1) The hand-over is the LAST thing readiness does: a
                        // start future dropped DURING the `/slots` read above still
                        // owes its stop, and gets it.
                        guard.armed = false;
                        return Readiness::Ready(Ready {
                            slots,
                            max_context,
                            info: BTreeMap::new(),
                            capabilities: Some(self.capabilities()),
                        });
                    }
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
                return Readiness::TimedOut;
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

    fn leased_addr(&self, lease: &crate::generate::Lease) -> EngineResult<SocketAddr> {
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
        Ok(addr)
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
            | EngineError::Asleep
            // A definite 400 from a live engine, never a death.
            | EngineError::ContextOverflow { .. } => false,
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
    /// A request the profile's caps cannot serve is refused there (`caps::caps_refusal`).
    fn generate_engine(
        &self,
        lease: crate::generate::Lease,
        request: crate::generate::GenRequest,
    ) -> EngineResult<crate::generate::GenStream> {
        let addr = self.leased_addr(&lease)?;
        if let Some(refusal) = super::caps::caps_refusal(&self.profile, &request) {
            return Err(refusal);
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
        self.stops.fetch_add(1, Ordering::SeqCst);
        match self.state() {
            RunState::Running { .. } | RunState::Starting { .. } => {}
            RunState::Down | RunState::Exited { .. } => return Ok(()),
        }
        let Some(tx) = self.commands() else {
            // The claim has not reached a spawn yet (no channel published):
            // there is nothing this call could stop.
            return Ok(());
        };
        if let RunState::Running {
            addr,
            ready_since: Some(_),
            ..
        } = self.state()
        {
            self.save_ready(addr).await;
        }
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

    async fn save_ready(&self, addr: SocketAddr) {
        if self.restoring.load(Ordering::SeqCst) {
            return;
        }
        let Some(save) = self.profile.save.as_ref() else {
            if !self.no_save_logged.swap(true, Ordering::SeqCst) {
                self.log_line(&format!(
                    "conversation save: not saved: profile {} has no save API",
                    self.profile.name
                ));
            }
            return;
        };
        let Some(slots) = self.profile.slots.as_ref() else {
            return;
        };
        if self
            .saving
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return;
        }
        let _saving = AtomicReset(&self.saving);
        if self.restoring.load(Ordering::SeqCst) {
            return;
        }
        let save_identity = self.launch.borrow().as_ref().map(|launch| launch.save_identity.clone());
        let Some(save_identity) = save_identity else {
            return;
        };
        let outcome = super::save::save_slots(
            addr,
            save,
            slots,
            &self.save_dir(),
            &super::save::file_prefix(&save_identity),
            self.bounds.probe,
        )
        .await;
        if let Some(line) = super::save::save_line(&outcome, save.bound_s, save.min_tokens) {
            self.log_line(&line);
        }
        self.save_totals.send_modify(|totals| totals.add(&outcome));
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
    /// The backend's `ctl` watch, weak so this thread does not keep the
    /// command channel alive on a backend drop; cleared when this owner ends so
    /// a stop cannot reach a dead or replaced child.
    ctl: std::sync::Weak<CtlWatch>,
    /// This owner's unique `ctl` registration id: `clear_ctl` clears only
    /// while `ctl` still holds THIS id, so a stale owner cannot wipe a
    /// newer owner's registration.
    ctl_id: u64,
    /// The per-launch attempt-end reporter (BP2): an attempt that may be
    /// retried stays out of the public `RunState::Exited` stream.
    attempt: watch::Sender<Option<AttemptEnd>>,
    /// True once readiness has been accepted: deaths after it publish publicly.
    promoted: Arc<AtomicBool>,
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

/// Clear the backend's `ctl` from an owner thread ending, only while the
/// backend still holds the watch (a dropped backend already closed the channel)
/// AND `ctl` still holds this owner's own registration id. A new start begun as soon
/// as an unload returns registers its own sender in `ctl`; an unconditional
/// clear from the stale owner would wipe that registration and disconnect the
/// new owner, which would then stop its own child.
fn clear_ctl(ctl: &std::sync::Weak<CtlWatch>, own: u64) {
    if let Some(ctl) = ctl.upgrade() {
        clear_ctl_sender(&ctl, own);
    }
}

/// Clear `ctl` only while it still holds `own`'s registration id (see `clear_ctl`).
fn clear_ctl_sender(ctl: &CtlWatch, own: u64) {
    ctl.send_if_modified(|slot| {
        if slot.as_ref().is_some_and(|(_, id)| *id == own) {
            *slot = None;
            true
        } else {
            false
        }
    });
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
            ctl,
            ctl_id,
            attempt,
            promoted,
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
                clear_ctl(&ctl, ctl_id);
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
                    if ended {
                        // Clear (owned-only) BEFORE answering: a caller that
                        // restarts as soon as unload returns must never race
                        // this owner's clear, and the sweep follows the answer.
                        clear_ctl(&ctl, ctl_id);
                        let _ = answer.send(match &outcome {
                            Ok(outcome) => Ok(outcome.clone()),
                            Err(note) => Err(note.clone()),
                        });
                        let _ = sweep(&Scope::Engine(marker.clone()));
                        return;
                    }
                    let _ = answer.send(match &outcome {
                        Ok(outcome) => Ok(outcome.clone()),
                        Err(note) => Err(note.clone()),
                    });
                }
                Err(RecvTimeoutError::Timeout) => {
                    let note = match child.reap() {
                        Ok(Some(status)) => Some(death_note_of(&log_path, &ExitSummary::of(&status))),
                        Ok(None) => None,
                        Err(e) => Some(format!("the engine could not be waited for: {e}")),
                    };
                    if let Some(note) = note {
                        // Ended on its own. Clear `ctl` FIRST so a stop in the
                        // retry gap sees no child to signal; then report the
                        // attempt internally while readiness is still running,
                        // or publicly if readiness was already promoted (or the
                        // start receiver is gone).
                        clear_ctl(&ctl, ctl_id);
                        let exit = Exit { pid, generation, note };
                        let public = promoted.load(Ordering::SeqCst)
                            || attempt
                                .send(Some(AttemptEnd {
                                    exit: exit.clone(),
                                    by_request: false,
                                }))
                                .is_err();
                        if public {
                            run.send(RunState::Exited {
                                exit,
                                by_request: false,
                            })
                            .ok();
                        }
                        let _ = sweep(&Scope::Engine(marker.clone()));
                        return;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => {
                    // The backend is gone: leave nothing running behind it.
                    // A `std` thread is immune to the runtime's shutdown —
                    // this is the path that makes the drop clean.
                    let _ = stop_owned(&mut child, pid, generation, &bounds, &log_path, &run);
                    clear_ctl(&ctl, ctl_id);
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

/// The tree this start reported, refreshed with the backend's process tree
/// helper ([`read_tree`], `crate::process::tree` — the same one the owner
/// thread reads the spawn's tree with): an engine forks its workers a moment
/// after the spawn's tree read (LB4's member fork), and a worker holding the
/// listen socket must count as ours. A refresh that fails (the root went
/// away between the `Running` check and the read) keeps the reported tree:
/// the ownership check only ever loses, never wins unproven.
fn refreshed_tree(reported: &[u32]) -> Vec<u32> {
    let mut tree = reported.to_vec();
    if let Some(&root) = tree.first() {
        if let Ok(live) = read_tree(root) {
            tree = live;
        }
    }
    tree
}

/// The ONE line a retry writes (BP2): the port given up and the next, into
/// the replica's own log — the engine crate carries no logging dependency of
/// its own (`process::spawn`'s warnings say the adapter logs), and the
/// replica's log is where a start's story is kept: the death note reads it.
/// Best effort: a log that cannot be written never fails the retry.
fn log_retry(log_path: &Path, given_up: u16, next: u16) {
    let line = format!("the child died address-in-use on port {given_up}: relaunching on port {next}\n");
    if let Ok(mut file) = std::fs::OpenOptions::new().create(true).append(true).open(log_path) {
        let _ = file.write_all(line.as_bytes());
    }
}

/// BP2 M1's re-claim between launches, as a pure function so the rule has a
/// unit test: the relaunch re-takes the start's hold on the backend only while
/// the state still names THIS start's child (`Running` or `Exited` with this
/// generation) AND no `stop_engine` came through since this start claimed —
/// `stopped` is that stop count's difference (the count now against the one
/// the start read before its first launch), so an unload or evict in the gap
/// cancels the relaunch even when it answered `Ok` through `stop_engine`'s
/// early return. The state goes back to `Starting` and the claim is re-taken
/// (`true`); anything else — an unload or evict that moved it on, a second
/// start that claimed it, a stop in the gap — answers `false` and the state
/// is left exactly as it is, for its new owner.
fn reclaim(state: &mut RunState, generation: Generation, stopped: bool) -> bool {
    match state {
        RunState::Exited { exit, .. } if !stopped && exit.generation == generation => {
            *state = RunState::Starting { generation };
            true
        }
        RunState::Running { generation: held, .. } if !stopped && *held == generation => {
            *state = RunState::Starting { generation };
            true
        }
        RunState::Down | RunState::Starting { .. } | RunState::Exited { .. } | RunState::Running { .. } => false,
    }
}

impl Backend for OpenAiChildBackend {
    fn conversation_saves(&self) -> Option<SaveTotals> {
        self.profile.save.as_ref().map(|_| self.save_totals())
    }

    fn stop_extra(&self) -> Duration {
        self.profile.save.as_ref().map_or(Duration::ZERO, |save| {
            Duration::from_secs(save.bound_s).saturating_add(self.bounds.probe)
        })
    }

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

    fn forward(
        &self,
        lease: crate::generate::Lease,
        path: &str,
        content_type: &str,
        body: Vec<u8>,
    ) -> impl Future<Output = EngineResult<Forwarded>> + Send {
        let addr = self.leased_addr(&lease);
        let bound = std::time::Duration::from_secs(self.profile.service_timeout_s);
        let run = self.run.subscribe();
        let path = path.to_string();
        let model = self
            .launch
            .borrow()
            .as_ref()
            .map_or_else(|| self.profile.name.clone(), |launch| launch.served.clone());
        let body = if content_type.starts_with("application/json") {
            match serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(&body) {
                Ok(mut object) => {
                    object.insert("model".to_owned(), serde_json::Value::String(model));
                    serde_json::to_vec(&object).unwrap_or(body)
                }
                Err(_) => body,
            }
        } else {
            body
        };
        let content_type = content_type.to_string();
        async move {
            let addr = addr?;
            match probe::post_through(addr, &path, &content_type, body, bound).await {
                Ok((status, content_type, body)) => Ok(Forwarded {
                    status,
                    content_type,
                    body,
                }),
                Err(e) => Err(error_or_death(run, e).await),
            }
        }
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

    /// The child's log file: [`Self::log_path`] (the inherent method).
    fn log_path(&self) -> Option<std::path::PathBuf> {
        Some(self.log_path())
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
            Ok((argv, _env, _port, fingerprint, _save_identity)) => (argv, fingerprint),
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

    #[test]
    fn the_save_prefix_ignores_the_cards() {
        let mut backend = alias_backend();
        backend
            .profile
            .env
            .push(("CUDA_VISIBLE_DEVICES".to_string(), "{cards}".to_string()));
        let Ok((_, _, _, first_fingerprint, first_save)) = backend.plan_launch(&alias_spec().with_cards(vec![1]))
        else {
            panic!("the first launch plans");
        };
        let Ok((_, _, _, second_fingerprint, second_save)) = backend.plan_launch(&alias_spec().with_cards(vec![3]))
        else {
            panic!("the second launch plans");
        };
        assert_ne!(
            first_fingerprint, second_fingerprint,
            "the cards remain in the launch fingerprint"
        );
        assert_eq!(first_save, second_save, "the save identity ignores the cards");
    }

    #[test]
    fn plan_launch_fills_the_save_dir() {
        let mut backend = alias_backend();
        backend.profile.argv.push("--slot-save-path".to_string());
        backend.profile.argv.push("{save_dir}".to_string());
        let (argv, _fingerprint) = planned(&backend, &alias_spec());
        let expected = backend.save_dir().to_string_lossy().into_owned();
        assert!(
            argv.windows(2)
                .any(|words| words[0] == "--slot-save-path" && words[1].as_str() == expected.as_str()),
            "the planned argv carries the replica's save folder: {argv:?}"
        );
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

    /// A running state under `generation`, for the reclaim rule's tests.
    fn running_at(generation: u64) -> RunState {
        RunState::Running {
            pid: 7,
            pids: vec![7],
            generation: Generation(generation),
            addr: SocketAddr::from(([127, 0, 0, 1], 9)),
            ready_since: None,
            last_ready: None,
            fingerprint: "f".to_string(),
        }
    }

    /// BP2 M1's re-claim between launches — the pure rule [`reclaim`] that
    /// `start_engine` runs through `send_if_modified`: only this start's own
    /// `Running`/`Exited` generation re-claims, and only while no `stop_engine`
    /// came through since the start claimed (`stopped`, from the stop count);
    /// it puts `Starting` back for the relaunch, and every other answer leaves
    /// the state exactly as it is. (The gap between the first child's end and
    /// the relaunch is also held open deterministically by
    /// [`RetryGap`](crate::openai_child::backend::RetryGap) in
    /// `tests/openai_child_bp2_retry.rs`; the pure rule carries the stop-count
    /// proof and [`an_unload_counts_as_a_stop_for_a_relaunching_start`] proves
    /// an unload leaves its count behind.)
    #[test]
    fn the_reclaim_between_launches_only_takes_this_starts_own_child() {
        let mut state = RunState::Exited {
            exit: Exit {
                pid: 7,
                generation: Generation(3),
                note: "bind: Address already in use".to_string(),
            },
            by_request: false,
        };
        // BP2 M1's gap: an unload or evict answered `Ok` through
        // `stop_engine`'s early `Exited` return WITHOUT moving the state, so
        // the state still reads as this start's own end — only the stop count
        // tells the relaunch the backend was taken.
        let before_stop = state.clone();
        assert!(
            !reclaim(&mut state, Generation(3), true),
            "a stop in the gap blocks the relaunch even when the end is this start's own"
        );
        assert_eq!(state, before_stop, "the state is left alone for the gap's owner");

        assert!(
            reclaim(&mut state, Generation(3), false),
            "the start's own end re-claims the hold"
        );
        assert_eq!(
            state,
            RunState::Starting {
                generation: Generation(3)
            }
        );

        let mut another_generation = RunState::Exited {
            exit: Exit {
                pid: 7,
                generation: Generation(4),
                note: "bind: Address already in use".to_string(),
            },
            by_request: false,
        };
        assert!(
            !reclaim(&mut another_generation, Generation(3), false),
            "another generation's end is not this start's"
        );
        assert_eq!(
            another_generation,
            RunState::Exited {
                exit: Exit {
                    pid: 7,
                    generation: Generation(4),
                    note: "bind: Address already in use".to_string(),
                },
                by_request: false,
            },
            "the state is left alone"
        );

        let mut starting = RunState::Starting {
            generation: Generation(4),
        };
        assert!(
            !reclaim(&mut starting, Generation(3), false),
            "a start in flight does not re-claim"
        );
        assert_eq!(
            starting,
            RunState::Starting {
                generation: Generation(4)
            }
        );

        let mut down = RunState::Down;
        assert!(!reclaim(&mut down, Generation(3), false), "Down is no child's end");
        assert_eq!(down, RunState::Down);

        let mut running = running_at(3);
        assert!(
            !reclaim(&mut running, Generation(3), true),
            "a stop in the gap blocks the relaunch even while this start's child is still the state"
        );
        assert!(matches!(running, RunState::Running { .. }));
        assert!(
            reclaim(&mut running, Generation(3), false),
            "this start's own running child re-claims for its relaunch"
        );
        assert_eq!(
            running,
            RunState::Starting {
                generation: Generation(3)
            }
        );

        let mut another_running = running_at(4);
        assert!(
            !reclaim(&mut another_running, Generation(3), false),
            "another generation's running child does not re-claim"
        );
        assert!(matches!(another_running, RunState::Running { .. }));
    }

    /// BP2 M1: the stop count is what a relaunching start's re-claim compares
    /// against, so EVERY `stop_engine` counts — including the one that ends
    /// through the early `Exited` return WITHOUT moving the state: an unload
    /// of a backend that never ran a child (`Down`) answers `Ok` and still
    /// counts, which is what tells a relaunch the gap was taken.
    #[tokio::test]
    async fn an_unload_counts_as_a_stop_for_a_relaunching_start() {
        let backend = alias_backend();
        let before = backend.stops.load(Ordering::SeqCst);
        assert_eq!(before, 0, "a fresh backend has never stopped");
        match backend.unload().await {
            Ok(()) => {}
            other => panic!("an unload of a backend with no child is Ok, got {other:?}"),
        }
        assert_eq!(
            backend.stops.load(Ordering::SeqCst),
            before + 1,
            "the unload counted as a stop"
        );
    }

    /// The failed re-claim in [`OpenAiChildBackend::decide_relaunch`] must not
    /// touch a `ctl` registration that is not the dead attempt's own: the
    /// dead owner already cleared its own registration by id, so a bare
    /// unconditional clear there would wipe a newer start that registered in
    /// the gap (unload saw `Exited`, returned `Ok`, bumped `stops`, and the
    /// reload registered first) and its owner would stop its own child.
    /// This drives `decide_relaunch` directly with that state: a stop came
    /// through (`stops` 1 against `stops_seen` 0), the state is still the
    /// dead attempt's `Exited`, and `ctl` holds a newer owner's id (999).
    /// The integration gap itself has no hook between the owner's `Exited`
    /// and the re-claim, so it cannot be forced without a sleep; this
    /// covers the decision instead. A plant restoring the bare clear fails
    /// the `ctl` assertion below.
    #[test]
    fn a_failed_reclaim_leaves_a_newer_owners_ctl_registration_alone() {
        let backend = alias_backend();
        let end = AttemptEnd {
            exit: Exit {
                pid: 7,
                generation: Generation(3),
                note: "bind: Address already in use".to_string(),
            },
            by_request: false,
        };
        assert!(backend
            .run
            .send(RunState::Exited {
                exit: end.exit.clone(),
                by_request: false,
            })
            .is_ok());
        backend.stops.store(1, Ordering::SeqCst);
        let (tx_newer, _rx_newer) = mpsc::channel::<Command>();
        assert!(backend.ctl.send(Some((tx_newer, 999))).is_ok());

        let retry = RetryState {
            picked: true,
            launches: 1,
            tried: vec![18123],
        };
        let result = backend.decide_relaunch(&alias_spec(), &end, 18123, &retry, Generation(3), 0);
        let EngineError::Start(note) = (match result {
            Err(error) => error,
            Ok(_) => panic!("a stop in the gap cancels the relaunch"),
        }) else {
            panic!("a cancelled relaunch is Start");
        };
        assert!(
            note.contains("stopped or taken"),
            "the error says the engine was stopped or taken while relaunching: {note}"
        );
        assert_eq!(
            backend.ctl.borrow().as_ref().map(|(_, id)| *id),
            Some(999),
            "the failed re-claim left the newer owner's `ctl` registration alone"
        );
        assert!(
            matches!(backend.state(), RunState::Exited { .. }),
            "the dead attempt's `Exited` is left as the state, got {:?}",
            backend.state()
        );

        // The id rule itself: clearing by a stale id is a no-op, clearing
        // by the registration's own id clears it.
        clear_ctl_sender(&backend.ctl, 7);
        assert_eq!(
            backend.ctl.borrow().as_ref().map(|(_, id)| *id),
            Some(999),
            "clearing by a stale id does not touch the newer registration"
        );
        clear_ctl_sender(&backend.ctl, 999);
        assert!(
            backend.ctl.borrow().is_none(),
            "clearing by the registration's own id clears it"
        );
    }
}
