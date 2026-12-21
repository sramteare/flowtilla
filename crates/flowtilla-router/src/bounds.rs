//! Every router-side timeout and bound value (single source, `docs/plan.md` §3,
//! plan §7.5).
//!
//! Each constant cites the Python line and the row of the constants table in
//! `docs/design-rules-scheduling.md` §7 or `docs/design-rules-cards-ram.md` §6
//! that names it. Values that belong to an engine (`DRAIN_FIFO_S`,
//! `WAKE_VRAM_WAIT_S`, the engine readiness bounds) live in
//! `flowtilla-engine`'s `bounds.rs` and are not repeated here.

use std::time::Duration;

/// A `park` answered busy is retried for this long before it is given up.
///
/// Python: `PARK_BUSY_WAIT_S = 3.0`, `serve/router.py` L34, used by `_park`
/// (rules S7, R3.2).
pub const PARK_BUSY_WAIT_S: Duration = Duration::from_secs(3);

/// One retry of a busy `park`.
///
/// Python: the 0.1 s step of `_park`'s retry, `serve/router.py` L1551
/// (rules S7, R3.2).
pub const PARK_BUSY_RETRY_S: Duration = Duration::from_millis(100);

/// How often the RAM-floor guard looks at the parked models.
///
/// Python: `GUARD_BEAT_S = 2.0`, `serve/router.py` L35 (rule R4.8).
pub const GUARD_BEAT_S: Duration = Duration::from_secs(2);

/// Free VRAM is compared in steps of this many MiB.
///
/// Python: `VRAM_STEP_MIB = 8192`, `serve/router.py` L36 (rule R1.3).
pub const VRAM_STEP_MIB: u64 = 8192;

/// How long a card's free MiB and process list are kept.
///
/// Python: `FREE_CACHE_S = 2.0`, `serve/router.py` L38 (rules R1.2, R1.3).
pub const FREE_CACHE_S: Duration = Duration::from_secs(2);

/// A process the router did not start holding more of this on a card takes the
/// card; 0 turns the check off.
///
/// Python: `OUTSIDE_MIB = 4096`, `serve/router.py` L39, compared strictly
/// (rule R1.1).
pub const OUTSIDE_MIB: u64 = 4096;

/// The worker's wait bound while a hold has a pid.
///
/// Python: `HOLD_BEAT_S = 0.05`, `serve/router.py` L41 (rule R2.3).
pub const HOLD_BEAT_S: Duration = Duration::from_millis(50);

/// How long a reserve's POST waits for its hold.
///
/// Python: `HOLD_ANSWER_S = 1.0`, `serve/router.py` L43 (rule R2.5).
pub const HOLD_ANSWER_S: Duration = Duration::from_secs(1);

/// The queue bound of a placed reserve that gave neither a pid nor `wait-s`
/// (P6.10 slice 1, beyond parity), so a vanished client leaves no orphan.
pub const PLACE_WAIT_DEFAULT: Duration = Duration::from_secs(3600);

/// How often the actor re-reads the pids the holds carry (rules R2.3, R2.7).
///
/// Python: `HOLD_BEAT_S = 0.05`, `serve/router.py` L41 - "the worker's wait is
/// bounded while a hold has a pid: a holder that exited is noticed" - which is
/// the beat `_hold_beat` (L1317-1320) bounds the worker's wait at, and the beat
/// R2.7's `_reap_holds` rides on every worker pass ("The worker notices within
/// `HOLD_BEAT_S`"). The Rust actor has no worker thread to bound, so the beat is
/// its own timer, armed at the same value while any hold carries a pid.
pub const HOLDER_BEAT: Duration = HOLD_BEAT_S;

/// The bound of one holder-pid reading (`Effect::PidProbe` and the holder beat).
///
/// Python: adapted: `_holder_alive` (`serve/router.py` L147-152) is a
/// `psutil.pid_exists` syscall with no bound at all, and its `OSError` arm leaves
/// the reservation alone; the Rust reading runs on a blocking task, so the actor
/// arms one (M6: every wait is bounded). 500 ms is half of [`HOLD_ANSWER_S`], the
/// reserve's own answer window: a reading that arrives after the POST answered
/// cannot answer it, and the holder beat re-reads every [`HOLDER_BEAT`] anyway,
/// so waiting longer than the window buys nothing.
pub const PID_PROBE_WAIT: Duration = Duration::from_millis(500);

/// How often a waiting reserve looks at its holds again.
///
/// Python: the 0.05 s poll of `_await_hold`, `serve/router.py` L1068
/// (rule R2.5).
pub const HOLD_POLL_S: Duration = Duration::from_millis(50);

/// The most free there is: a card NVML cannot read, and a held candidate.
///
/// Python: `BEST_STEP = float("inf")`, `serve/router.py` L44 (rule R1.3).
pub const BEST_STEP: f64 = f64::INFINITY;

/// How long a worker that errors on every pass waits before it tries again.
///
/// Python: `WORKER_BACKOFF_S = 0.05`, `serve/router.py` L45 (rule F5).
pub const WORKER_BACKOFF_S: Duration = Duration::from_millis(50);

/// How often the same worker error is printed at most once.
///
/// Python: `WORKER_ERR_S = 1.0`, `serve/router.py` L47 (rule F5).
pub const WORKER_ERR_S: Duration = Duration::from_secs(1);

/// The sessions a pool remembers, most recently used last.
///
/// Python: `POOL_SESSION_LIMIT = 1024`, `serve/router.py` L59 (rule P2).
pub const POOL_SESSION_LIMIT: usize = 1024;

/// The recent prefixes a replica keeps.
///
/// Python: `POOL_PREFIX_LIMIT = 16`, `serve/router.py` L60 (rule P2).
pub const POOL_PREFIX_LIMIT: usize = 16;

/// The characters a prompt prefix is cut to.
///
/// Python: `POOL_PREFIX_CHARS = 4096`, `serve/router.py` L61 (rules T1, P2).
pub const POOL_PREFIX_CHARS: usize = 4096;

/// A prefix shorter than this on either side shares nothing.
///
/// Python: the 32-char minimum of `prefix_length`, `serve/router.py` L68
/// (rule P2).
pub const PREFIX_MIN_CHARS: usize = 32;

/// A preferred replica is kept while it is this far from the least loaded.
///
/// Python: the preference gap of `_grant`, `serve/router.py` L1255
/// (`docs/design-rules-cards-ram.md` §6; rule P2).
pub const PREFERENCE_GAP: u64 = 2;

/// How often a queued request looks for a client hang-up.
///
/// Python: `TURN_POLL_S = 0.5`, `serve/handler.py` L90 (rule T10).
pub const TURN_POLL_S: Duration = Duration::from_millis(500);

/// How often a waiting request watches its client's socket.
///
/// Python: the 0.5 s client watch, `serve/handler.py` L375 (rule T10).
pub const CLIENT_WATCH_S: Duration = Duration::from_millis(500);

/// How often a queued stream writes a keep-alive.
///
/// Python: `QUEUE_BEAT_S = 10.0`, `serve/service.py` L69 (rule T10).
pub const QUEUE_BEAT_S: Duration = Duration::from_secs(10);

/// How many finished requests a model's history keeps, newest last.
///
/// Python: `collections.deque(maxlen=500)`, `serve/service.py` L226
/// ("finished requests, newest last") - the `requests` log
/// `GET /metrics?model=` reads (rule F3).
pub const HISTORY_LIMIT: usize = 500;

/// The shortest idle period an idle check runs at.
///
/// Python: the lower bound of `max(1, min(30, s/4))`, `serve/service.py` L949
/// and L1000 (rule F10).
pub const IDLE_PERIOD_MIN_S: u64 = 1;

/// The longest idle period an idle check runs at.
///
/// Python: the upper bound of `max(1, min(30, s/4))`, `serve/service.py` L949
/// and L1000 (rule F10).
pub const IDLE_PERIOD_MAX_S: u64 = 30;

/// The divisor of the idle bound the idle period is a quarter of.
///
/// Python: the `/4` of `max(1, min(30, s/4))`, `serve/service.py` L949
/// (rule F10).
pub const IDLE_PERIOD_DIVISOR: u64 = 4;

/// How long a turn may wait in the queue before it fails.
///
/// Python: adapted: `docs/design.md` §8 ("A queue deadline (30 min default)
/// where the Python waits until the client leaves"); the Python has no such
/// bound (`serve/router.py` L732-738 waits until the client leaves).
#[allow(clippy::duration_suboptimal_units)] // the rule's table says 30 min
pub const QUEUE_DEADLINE: Duration = Duration::from_secs(30 * 60);

/// How long a drain may hold a busy model's new turns before it gives up.
///
/// P6.7 extension, no Python counterpart: how long a drain may hold a busy
/// model's new turns before it gives up; kept well under `QUEUE_DEADLINE`.
pub const REPLACE_DRAIN_WAIT: Duration = Duration::from_secs(300);

/// How long a resident must have stood idle before a drain may unload it to
/// grow another model (P6.7 grow-evict, no Python counterpart).
pub const GROW_EVICT_IDLE: Duration = Duration::from_secs(120);
/// How long after a shrink no grow-evict may unload anything (P6.7 grow-evict
/// hysteresis, no Python counterpart).
pub const GROW_EVICT_COOLDOWN: Duration = Duration::from_secs(600);

/// How long a registered engine op may run before it is failed and swept.
///
/// Python: adapted: the Python bounds no engine op the router starts; the Rust
/// core gives every registered op a deadline (`docs/design.md` §3.1: the actor
/// runs each effect "with the op's deadline"; §3.3: an overrun is `OpDone {
/// Err(TimedOut) }`; M6: every non-idle state has a deadline). 30 min is the
/// core's wait bound (`QUEUE_DEADLINE`) and covers a swap's claimed load: it
/// waits for the old's ending (the engine's own shutdown bounds, at most
/// `QUIT_DISK_S + TERM_S + KILL_S`) and then for the load (the engine's own
/// readiness bound, `ENGINE_READY_S`).
#[allow(clippy::duration_suboptimal_units)] // the core's wait bound is 30 min
pub const OP_DEADLINE: Duration = Duration::from_secs(30 * 60);

/// How long a tombstone stands for a spent turn id.
///
/// Python: adapted: `docs/plan.md` §13 ("tombstones expire"); the Python has no
/// tombstones at all. 60 s covers the longest lag a late report can have: the
/// client-write deadline (`docs/design.md` §3.2, 60 s without progress) and
/// the engine's drain (`DRAIN_FIFO_S`, 60 s). After it the id is spent no
/// more and a report naming it is taken as new.
pub const TOMBSTONE_TTL: Duration = Duration::from_secs(60);

/// How long a request waits for its model to register, then gets a 503.
///
/// Python: `REGISTER_WAIT_S = 60.0`, `serve/startup.py` L15 (rule 12c).
pub const REGISTER_WAIT_S: Duration = Duration::from_secs(60);

/// The `Retry-After` a start-up 503 carries.
///
/// Python: `RETRY_AFTER_S = 5`, `serve/startup.py` L16 (rule R4.10).
pub const RETRY_AFTER_S: u64 = 5;

/// The `--ram-reserve-mib` a model gets when its entry does not name one, and
/// the margin a model's RAM reserve gets on top of the floor. Task A6: these are
/// the one source, defined once in `flowtilla-config` next to the `ram_floor_of`
/// rule that reads them; the router's `ram::floor_of` calls into that rule. The
/// config crate is the lower crate both may use (`tools/deps-allowed.toml`: the
/// router may depend on config, config depends on nothing, so config cannot hold
/// the router copy and the rule lives here instead).
///
/// Python: `RAM_RESERVE_DEFAULT_MIB = 2048` and `RAM_FLOOR_BEAT_MIB = 1024`,
/// `basalt-ram-room` `serve/server.py` L487-488 (rule R4.7).
pub use flowtilla_config::cli::{RAM_FLOOR_BEAT_MIB, RAM_RESERVE_DEFAULT_MIB};

/// The floor a server with no `--ram-reserve-mib` anywhere runs at.
///
/// Python: the sum of the two above, `basalt-ram-room` `serve/server.py`
/// L487-488 (rule R4.7).
pub const RAM_FLOOR_DEFAULT_MIB: u64 = RAM_RESERVE_DEFAULT_MIB + RAM_FLOOR_BEAT_MIB;

/// How many hex characters of the launch-flags hash key a RAM need.
///
/// Python: `sha256(...).hexdigest()[:12]`, `basalt-ram-room` `serve/router.py`
/// L126-130 (rule R4.4).
pub const FLAGS_HASH_CHARS: usize = 12;

/// How many processes NVML lists for one card.
///
/// Python: the 64-row bound of `serve/util/vram.py` L39-43 (rule R1.2).
pub const NVML_PROCESSES_PER_CARD: usize = 64;

/// The smallest model-cache budget the router accepts.
///
/// Python: a budget under 1 MiB is a `ValueError`, `serve/parking.py` L11-74
/// (rule R3.1).
pub const CACHE_MIN_MIB: u64 = 1;

/// The RAM a sleep leaves free on the machine.
///
/// Python: `SLEEP_RAM_MARGIN_MIB = 8192`, a `Service` class attribute before
/// `sleep`, `serve/service.py` L823 (rule R3.2).
pub const SLEEP_RAM_MARGIN_MIB: u64 = 8192;

// --------------------------------------------------------------------------------
// The actor's bounds (task 12b: moved out of `crate::actor::channel`, which
// is where task 12a had to leave them; plan §7.5 makes this file the single
// source of every router-side bound).
// --------------------------------------------------------------------------------

/// The bounded command channel's depth: the backlog of new work one
/// handler-flood may leave standing before a send starts answering
/// [`crate::actor::RouterError::Busy`] (back-pressure, `docs/design.md` §3.3:
/// "Bounded, for new work only (`Join`, `Reserve`, `Load`, ...), so a flood of
/// requests applies back-pressure at the HTTP layer instead of growing
/// memory").
///
/// Flowtilla choice: `docs/design.md` §3.3 names the bound's kind but not its
/// number. 1024 is the same order as the pool's session limit
/// ([`POOL_SESSION_LIMIT`]), large enough that a healthy router never feels it
/// and small enough that the backlog stays a visible queue, not a hidden one.
pub const WORK_QUEUE_CAPACITY: usize = 1024;

/// How long `stop()` lets the effect tasks run out before the actor aborts
/// them and ends (`docs/design.md` §3.3: shutdown waits for the op tasks,
/// bounded; rule F11 waits for the sleep-control op before it closes the
/// engines).
///
/// Python: the engine's own shutdown ladder - `QUIT_S` + `TERM_S` + `KILL_S`
/// (`serve/engine/process.py` L86 and the `close` steps, held in
/// `flowtilla_engine::bounds`): an effect task that outlives even the hard
/// kill will not answer, so waiting past it says nothing new.
pub const OP_DRAIN_WAIT: Duration = Duration::from_secs(
    flowtilla_engine::bounds::QUIT_S + flowtilla_engine::bounds::TERM_S + flowtilla_engine::bounds::KILL_S,
);

/// The bound of one engine's own shutdown ladder when its launch has a
/// disk conversation tier: `QUIT_DISK_S` + `TERM_S` + `KILL_S`
/// (`serve/engine/process.py::ProcessEngine.close`). The plain ladder
/// ([`OP_DRAIN_WAIT`]) is the same sum with `QUIT_S` in place of
/// `QUIT_DISK_S`; a disk-tier engine may need minutes to write its
/// conversations on `QUIT`, so bounding its end by the plain ladder cuts
/// the write short.
pub const DISK_END_WAIT: Duration = Duration::from_secs(
    flowtilla_engine::bounds::QUIT_DISK_S + flowtilla_engine::bounds::TERM_S + flowtilla_engine::bounds::KILL_S,
);

/// The slack [`end_wait`] adds over the engine's own ladder: an engine
/// that ends on its last rung is not raced into the kill list by a bound
/// that runs out at the same instant the ladder does.
pub const END_WAIT_SLACK: Duration = Duration::from_secs(5);

/// The bound of one engine's end in the shutdown's sequence: its own
/// ladder, the disk-tier one when `disk_tier` and the plain one otherwise,
/// plus [`END_WAIT_SLACK`] over that ladder.
#[must_use]
pub const fn end_wait(disk_tier: bool) -> Duration {
    if disk_tier {
        DISK_END_WAIT.saturating_add(END_WAIT_SLACK)
    } else {
        OP_DRAIN_WAIT.saturating_add(END_WAIT_SLACK)
    }
}

/// The bound [`crate::actor::RouterHandle::stop`] puts on the whole stop
/// for a router with `engine_count` engines: the effect-task drain at the
/// disk-tier bound ([`end_wait`] with `true`), since a disk-tier unload
/// in flight makes the drain wait that long, then each engine's ladder run
/// one after another (the Python closes them in sequence,
/// `serve/server.py::main`'s stop path), each at its per-engine bound
/// [`end_wait`] at the worst-case disk-tier ladder (slack included), plus
/// the 10 s belt below. Python closes them in sequence, so a fixed bound
/// sized for one engine would cut a second disk-tier engine's write short.
#[must_use]
pub fn stop_wait_for(engine_count: usize) -> Duration {
    end_wait(true)
        .saturating_add(end_wait(true).saturating_mul(u32::try_from(engine_count).unwrap_or(u32::MAX)))
        .saturating_add(Duration::from_secs(10))
}

/// The slack [`crate::actor::RouterHandle::stop`] adds to [`OP_DRAIN_WAIT`]
/// before it gives up on the actor task itself: the actor's own bound is the
/// drain wait,
/// and this is the belt for a wedged one. Every wait in the actor is bounded
/// (`docs/design.md` §3.1), so this can only fire on a bug; it then costs the
/// caller the `Core`, which only the actor holds.
///
/// Flowtilla choice: the drain bound plus a 10 s belt (the value of
/// [`QUEUE_BEAT_S`], the Python's longest keep-alive beat, `serve/service.py`
/// L69) - long enough that a healthy actor is never cut off, short enough that
/// a wedged one does not hold the shutdown host.
///
/// Kept for callers that bound a single drain; [`crate::actor::RouterHandle::stop`]
/// itself uses [`stop_wait_for`] over its engine count, since the engines'
/// ladders run one after another after the drain.
pub const STOP_WAIT: Duration = OP_DRAIN_WAIT.saturating_add(Duration::from_secs(10));

/// The bound of one machine reading (`Effect::ReadRam`): the actor reads the
/// hardware on a blocking task and waits no longer than this
/// (`docs/design.md` §3.1: "The actor runs each effect in its own task, with
/// the op's deadline"; a reading has no core deadline, so the actor arms one).
///
/// Flowtilla choice: the Python's NVML call has no bound at all
/// (`serve/util/vram.py` L39-43, rule R1.2), so the number is ours. 5 s is
/// past two [`FREE_CACHE_S`] ages: a reading that arrived later could not be
/// used anyway, so waiting longer than that for one buys nothing.
pub const MACHINE_READ_WAIT: Duration = Duration::from_secs(5);

/// The bound of a room hold's wait for the reading it asked for (rule R4.6 step 4's
/// "re-read and repeat", made bounded per M6: every wait is bounded,
/// `docs/design.md` §3.1).
///
/// Python: adapted: the Python's `_make_room` re-reads under `park_lock` and so
/// waits inline (`serve/router.py` L1078-1127); the Rust hold waits for the
/// machine reading it asked for (`Effect::ReadRam`) to come back, and that read is
/// bounded at [`MACHINE_READ_WAIT`] - a read that overruns its bound or whose task
/// dies never reports (`crate::actor::core_task`), so the hold cannot wait on one
/// for ever. [`MACHINE_READ_WAIT`] plus one second of slack: the slack is the
/// actor's own - the read is armed at `MACHINE_READ_WAIT` and the hold's bound is
/// checked at a `Tick`, so a reading that arrives just inside the read's own bound
/// is not asked for again.
pub const ROOM_READ_WAIT: Duration = MACHINE_READ_WAIT.saturating_add(Duration::from_secs(1));

/// How many times a room hold asks for its reading again after
/// [`ROOM_READ_WAIT`] ran out without one arriving.
///
/// Python: adapted: as [`ROOM_READ_WAIT`], the Python has no such count - its loop
/// reads inline under `park_lock` - and M6 bounds the wait instead. Two re-asks
/// past the first are a machine the router cannot read, and R4.9 lets the check
/// decide on the figure it has rather than hold the load for ever.
pub const ROOM_READ_RETRIES: u32 = 2;

/// The bound of one RAM-needs ledger write (`Effect::PersistRamNeeds`): a
/// persist that overruns is logged, and the books carry on without it (rule
/// R4.4: a failed write is only ever logged, via `Event::PersistFailed`).
///
/// Flowtilla choice: the Python writes `ram-needs.json` inline with no bound
/// (`basalt-ram-room` `serve/router.py`, rule R4.4), so the number is ours.
/// 10 s (the value of [`QUEUE_BEAT_S`]) covers a local write on a loaded
/// machine, and rule R4.4 already allows the write to be lost with a log.
pub const PERSIST_WAIT: Duration = Duration::from_secs(10);

/// How long a load waits for the free VRAM it needs to be given back.
///
/// Python: the 15 s deadline of `Service._ensure_loaded`'s free-VRAM wait,
/// `serve/service.py` L487 ("memory just released elsewhere may take a moment").
#[allow(clippy::duration_suboptimal_units)] // the Python's wait is 15 s
pub const MIN_FREE_VRAM_WAIT_S: Duration = Duration::from_secs(15);

/// How often a load that is waiting for free VRAM looks at it again.
///
/// Python: the 0.5 s poll of the same wait, `serve/service.py` L489.
pub const MIN_FREE_VRAM_POLL_S: Duration = Duration::from_millis(500);

/// How many times a start that exited before its READY line is retried.
///
/// Python: `SWAP_START_TRIES = 2`, `serve/server.py` L62 ("a swap's load: a second
/// try for VRAM still being released, not a third for clients to wait on"), which
/// `Service.ensure_loaded` passes to `ProcessEngine.restart(tries=..)`
/// (`serve/service.py` L515; the engine's own default is 3,
/// `serve/engine/process.py` L714).
pub const RESTART_TRIES: u32 = 2;

/// How long a replica's restart tries are counted in.
///
/// Python: adapted: `ProcessEngine.restart(tries)` bounds the tries of one call and
/// waits `RESTART_RETRY_S` (15.0 s, `serve/engine/process.py` L713) between them,
/// so one restart spans at most `RESTART_TRIES * RESTART_RETRY_S`; the Core counts
/// the tries per window because it has no call to bound them on and owns no clock
/// (`docs/design.md` §4.1). 30 s is that product.
#[allow(clippy::duration_suboptimal_units)] // the tries of one restart span 30 s
pub const RESTART_WINDOW_S: Duration = Duration::from_secs(30);

/// How long a model's totals reset may stay pending before the core's sweep
/// ends it as failed (TM10b-2a M2): the accounting hook reports every outcome
/// itself, so this only bounds a hook that never reports. Python holds
/// `status_lock` for the file reset alone, with no bound (basalt @ 0db0a4faa
/// serve/handler.py 737-742).
///
/// Python: adapted, no counterpart. 120 s exceeds the server's own bounds on
/// the reset (its route answer and the totals owner's answer, 30 s each) with
/// room for the requests queued ahead of it.
pub const TOTALS_RESET_DEADLINE: Duration = Duration::from_secs(120);
