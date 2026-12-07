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

/// How long a request waits for its model to register, then gets a 503.
///
/// Python: `REGISTER_WAIT_S = 60.0`, `serve/startup.py` L15 (rule 12c).
pub const REGISTER_WAIT_S: Duration = Duration::from_secs(60);

/// The `Retry-After` a start-up 503 carries.
///
/// Python: `RETRY_AFTER_S = 5`, `serve/startup.py` L16 (rule R4.10).
pub const RETRY_AFTER_S: u64 = 5;

/// The `--ram-reserve-mib` a model gets when its entry does not name one.
///
/// Python: `RAM_RESERVE_DEFAULT_MIB = 2048`, `basalt-ram-room`
/// `serve/server.py` L487 (rule R4.7).
pub const RAM_RESERVE_DEFAULT_MIB: u64 = 2048;

/// The margin a model's RAM reserve gets on top of the floor.
///
/// Python: `RAM_FLOOR_BEAT_MIB = 1024`, `basalt-ram-room` `serve/server.py`
/// L488 (rule R4.7).
pub const RAM_FLOOR_BEAT_MIB: u64 = 1024;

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

/// How many seeds the reference fuzz runs.
///
/// Python: `FUZZ_SEEDS = 50`, `serve/tests/test_router_fuzz.py` L196-210
/// (`docs/design-rules-cards-ram.md` §6).
pub const FUZZ_SEEDS: u64 = 50;

/// How long a fuzzed chat request may take.
///
/// Python: the 10 s chat bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_CHAT_S: Duration = Duration::from_secs(10);

/// How long a fuzzed cards POST may take.
///
/// Python: the 2 s cards bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_CARDS_POST_S: Duration = Duration::from_secs(2);

/// How long a fuzzed settle may take.
///
/// Python: the 4 s settle bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_SETTLE_S: Duration = Duration::from_secs(4);

/// How long a fuzzed thread may run.
///
/// Python: the 15 s thread bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_THREAD_S: Duration = Duration::from_secs(15);

/// How long the final request of a fuzz run may take.
///
/// Python: the 10 s final bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_FINAL_S: Duration = Duration::from_secs(10);

/// How many cards a fuzz run reserves.
///
/// Python: the 2-card bound, `serve/tests/test_router_fuzz.py` L196-210.
pub const FUZZ_CARDS: u32 = 2;
