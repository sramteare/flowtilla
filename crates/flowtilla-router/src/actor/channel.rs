//! The actor's channel types and the bounds the actor waits with
//! (`docs/plan.md` §6, task 12a; `docs/design.md` §3.1, §3.3).
//!
//! Two channels run into the actor (`docs/design.md` §3.3): the unbounded one
//! carries everything that reports or ends something and must never be dropped
//! or block its sender, and the bounded one carries new work only, so a flood
//! of requests answers back-pressure at once instead of growing memory. The
//! actor never sends to its own bounded channel.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use tokio::sync::oneshot;

use crate::core::types::{Event, Reply, TurnId};

/// The bounded channel's capacity: the backlog of new work one handler-flood
/// may leave standing before a send starts answering [`RouterError::Busy`]
/// (back-pressure, `docs/design.md` §3.3: "Bounded, for new work only
/// (`Join`, `Reserve`, `Load`, ...), so a flood of requests applies
/// back-pressure at the HTTP layer instead of growing memory").
///
/// `docs/design.md` names the bound's kind but not its number; 1024 is the
/// same order as the pool's session limit (`bounds::POOL_SESSION_LIMIT`),
/// large enough that a healthy router never feels it and small enough that the
/// backlog is a visible queue, not a hidden one.
///
/// TODO(task 12 review): this bound belongs in `crate::bounds`, the single
/// source of every router-side bound (plan §7.5); it lives here only because
/// `bounds.rs` is frozen for task 12a.
pub const WORK_QUEUE_CAPACITY: usize = 1024;

/// How long `stop()` lets the effect tasks run out before the actor aborts
/// them and ends (`docs/design.md` §3.3: shutdown "waits (bounded) for op
/// tasks"). The sum of the engine's own shutdown ladder (`QUIT_S + TERM_S +
/// KILL_S` from `flowtilla-engine`'s bounds): an effect task that outlives
/// even the hard kill will not answer, so waiting past it says nothing new.
///
/// TODO(task 12 review): a router-side bound; belongs in `crate::bounds`
/// (plan §7.5), which task 12a may not edit.
pub const OP_DRAIN_WAIT: Duration = Duration::from_secs(
    flowtilla_engine::bounds::QUIT_S + flowtilla_engine::bounds::TERM_S + flowtilla_engine::bounds::KILL_S,
);

/// The slack `RouterHandle::stop()` adds to [`OP_DRAIN_WAIT`] before it gives
/// up on the actor task itself: the actor's own bound is the drain wait, and
/// this is the belt for a wedged one. Every wait in the actor is bounded
/// (`docs/design.md` §3.1), so this can only fire on a bug; it then costs the
/// caller the `Core`, which only the actor holds.
pub const STOP_WAIT: Duration = OP_DRAIN_WAIT.saturating_add(Duration::from_secs(10));

/// The bound of one machine reading (`Effect::ReadRam`): the actor reads the
/// hardware on a blocking task and waits no longer than this
/// (`docs/design.md` §3.1: "The actor runs each effect in its own task, with
/// the op's deadline"; a reading has no core deadline, so the actor arms one).
///
/// TODO(task 12 review): belongs in `crate::bounds` (plan §7.5).
pub const MACHINE_READ_WAIT: Duration = Duration::from_secs(5);

/// The bound of one RAM-needs ledger write (`Effect::PersistRamNeeds`): a
/// persist that overruns is logged, and the books carry on without it (rule
/// R4.4: a failed write is only ever logged, via `Event::PersistFailed`).
///
/// TODO(task 12 review): belongs in `crate::bounds` (plan §7.5).
pub const PERSIST_WAIT: Duration = Duration::from_secs(10);

/// Why a command did not reach the actor, or never got an answer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouterError {
    /// The bounded work channel is full: new work is refused at once, which
    /// is the back-pressure `docs/design.md` §3.3 puts at the HTTP layer.
    Busy,
    /// The actor is gone (stopped, panicked, or never had the channel): the
    /// command was not taken, or its answer will never come.
    Closed,
    /// `stop()` waited its bound and the actor task did not end: only a
    /// wedged actor can do this, and it costs the caller the `Core` (only the
    /// actor owns it).
    StopTimedOut,
}

impl std::fmt::Display for RouterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy => f.write_str("the router's work queue is full"),
            Self::Closed => f.write_str("the router actor is gone"),
            Self::StopTimedOut => f.write_str("the router actor did not stop within its bound"),
        }
    }
}

impl std::error::Error for RouterError {}

/// Which waiting command, if any, a `Reply` effect without its own turn id
/// belongs to, and which turn key a turn-keyed command registers under
/// (`docs/design.md` §3.2: the reply names the turn the handler took).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplyOwner {
    /// A `Join`/`Preload`/`Load`: its reply answers the turn it carries, and
    /// a turn the core took stays keyed until its grant or failure.
    TurnBased(TurnId),
    /// A `Reserve` (rule R2.5): its reply is answered by the hold it books
    /// (`Reply::Reserved` names the hold, and a hold's `turn` is this
    /// command's turn id), so it keys both ways.
    Reserve(TurnId),
    /// A command whose reply carries no id at all: it belongs to the command
    /// the core is answering right now, and nothing later.
    None,
}

impl ReplyOwner {
    /// The turn the reply router keys this command by, where it has one.
    pub(crate) fn turn(self) -> Option<TurnId> {
        match self {
            Self::TurnBased(turn) | Self::Reserve(turn) => Some(turn),
            Self::None => None,
        }
    }
}

/// One command on the bounded channel: the event and, where the command was
/// asked to be answered, the oneshot its `Reply` effect goes back on.
#[derive(Debug)]
pub(crate) struct Msg {
    /// The event the core takes.
    pub event: Event,
    /// The waiting command's reply channel, if it waits for one.
    pub waiter: Option<oneshot::Sender<Reply>>,
    /// Which key the reply router keys the waiter by after the event.
    pub owner: ReplyOwner,
}

/// The awaiting side of a command: resolves with the core's `Reply` when the
/// actor answers it, or with [`RouterError::Closed`] when the actor ends (or
/// drops the reply) without an answer — no waiter is ever left hanging
/// (`docs/design.md` §3.3; the invariant task 12a tests: stop answers every
/// pending oneshot).
#[derive(Debug)]
pub struct ReplyWaiter {
    turn: Option<TurnId>,
    rx: oneshot::Receiver<Reply>,
}

impl ReplyWaiter {
    /// Assemble a waiter over the reply channel the actor was given.
    pub(crate) fn new(turn: Option<TurnId>, rx: oneshot::Receiver<Reply>) -> Self {
        Self { turn, rx }
    }

    /// The turn this command took, where the command took one (`Join`,
    /// `Preload`, `Load`, `Reserve`): the ids come from the core's own never-
    /// reused counters (`docs/design.md` §3.2), allocated before the send.
    #[must_use]
    pub fn turn(&self) -> Option<TurnId> {
        self.turn
    }
}

impl Future for ReplyWaiter {
    type Output = Result<Reply, RouterError>;

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        Pin::new(&mut self.rx).poll(cx).map_err(|_| RouterError::Closed)
    }
}
