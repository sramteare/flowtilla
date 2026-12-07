//! The router actor: the owning tokio task, the effect runner and the two
//! channels (`docs/plan.md` §6, tasks 12a–12b; `docs/design.md` §3.1, §3.3).
//!
//! One task owns the `Core` and is its only writer. Two channels run into it:
//! unbounded for everything that reports or ends something (`Leave`,
//! `Unsubmitted`, `OpDone`, `Spawned`, `RequestEnded`, `ProcessExited`, `Hw`,
//! ticks, `Stop`), bounded for new work only (`Join`, `Reserve`, `Load`,
//! `Preload`, `Unload`, `SleepControl`, `Views`), so a flood of requests
//! answers back-pressure at the HTTP layer instead of growing memory. The
//! actor never sends to its own bounded channel. Every event goes through
//! `Core::handle`, and every effect the core asks for runs as its own bounded
//! task whose answer comes back as an event.
//!
//! The file split (task 12a): [`channel`] holds the two-channel types and the
//! bounds the actor waits with, [`backend`] the engine seam and the effect
//! hooks, [`core_task`] the loop and the effect runner, and [`handles`] the
//! `Router`/`RouterHandle` command surface. The root stays a declaration and
//! re-export only: the submodules never reach back into it, so the module
//! graph is a tree.

mod backend;
mod channel;
mod core_task;
mod handles;

pub use backend::{BoxedFuture, Hooks, KillHook, PersistHook, ReplicaBackend};
pub use channel::{
    ReplyWaiter, RouterError, MACHINE_READ_WAIT, OP_DRAIN_WAIT, PERSIST_WAIT, STOP_WAIT, WORK_QUEUE_CAPACITY,
};
pub use handles::{Router, RouterHandle};
