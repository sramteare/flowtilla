//! Every engine-side timeout and bound value (single source, `docs/plan.md` §3,
//! plan §7.5).
//!
//! Each constant cites its Python original; the tables of
//! `docs/design-rules-scheduling.md` (§constants) keep the router-side ones.

/// How long a start waits for the engine's READY line, then it is killed and
/// the start fails.
///
/// Python: `ENGINE_READY_S = 900.0`, `serve/engine/process.py` L85.
pub const ENGINE_READY_S: u64 = 900;

/// An engine's time to end after `QUIT` before it gets `SIGTERM`.
///
/// Python: `QUIT_S = 20.0`, `serve/engine/process.py` L86.
pub const QUIT_S: u64 = 20;

/// ... `QUIT` with a disk conversation tier: it writes the conversations it
/// holds first.
///
/// Python: `QUIT_DISK_S = 300.0`, `serve/engine/process.py` L87.
pub const QUIT_DISK_S: u64 = 300;

/// A terminated engine's time to die before it gets `SIGKILL`.
///
/// Python: the `terminate(); proc.wait(timeout=20)` step of
/// `ProcessEngine.close`, `serve/engine/process.py`.
pub const TERM_S: u64 = 20;

/// A killed engine's time to die; past it the engine is `EngineStuck`.
///
/// Python: the `kill(); proc.wait(timeout=20)` step of `ProcessEngine.close`,
/// `serve/engine/process.py`.
pub const KILL_S: u64 = 20;

/// A swap-out or evict waits for the model's fifo this long, then reports
/// `EngineStuck`.
///
/// Python: `DRAIN_FIFO_S = 60.0`, `serve/service.py` L70
/// (`docs/design-rules-scheduling.md` constants table).
pub const DRAIN_FIFO_S: u64 = 60;

/// A wake waits this long for the VRAM its parked state needs.
///
/// Python: `WAKE_VRAM_WAIT_S = 15.0`, a `Service` class attribute before
/// `_wake_vram_check` (`docs/design-rules-scheduling.md` constants table).
pub const WAKE_VRAM_WAIT_S: u64 = 15;

/// A `park` answered busy is retried for this long before it is given up.
///
/// Python: `PARK_BUSY_WAIT_S = 3.0`, `serve/router.py` L34
/// (`docs/design-rules-scheduling.md` constants table).
pub const PARK_BUSY_WAIT_S: u64 = 3;

/// One engine VRAM command (`VRAM`, `SLEEP`, `WAKE`) may take this long.
///
/// Python: the `timeout: float = 120.0` default of `ProcessEngine.vram`,
/// `ProcessEngine.sleep` and `ProcessEngine.wake`, `serve/engine/process.py`
/// L778, L786, L805.
pub const ENGINE_OP_S: u64 = 120;
