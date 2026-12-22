//! The actor task itself: one task owning the `Core`, the biased two-channel
//! loop with the deadline timer, and the effect runner (`docs/plan.md` §6,
//! task 12a; `docs/design.md` §3.1, §3.3).
//!
//! All router state lives in the [`Core`] this task owns and is its only
//! writer: every event goes through `Core::handle` here, and every effect the
//! core asks for runs in its own task bounded by the op's deadline, whose
//! answer the loop reaps as `Event::OpDone` (§3.1: "the actor runs each effect
//! in its own task, with the op's deadline").
//!
//! Task 12b made the loop the supervisor as well (design.md §3.3): a panic in
//! an effect task is polled away into a failed `OpDone`, an op past its
//! deadline has its task stopped and is reported failed, an effect task that
//! dies without an answer at all is caught as a `JoinError` and logged, and a
//! completion the core no longer has is the core's stale-report rule (it logs
//! and ignores it, `crate::core::dispatch`). `Actor::finish` is the shutdown
//! order: no new work, the running effects end bounded, every waiter answered,
//! then the engines in the Python's order - the loaded model before the parked
//! ones - each with a bounded wait, then the end (rule F11).

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use flowtilla_engine::backend::{Generation as EngineGeneration, LaunchSpec, ParkCheck, SpawnReport, Spawned};
use flowtilla_engine::outcome::EngineResult;
use flowtilla_hw::hardware::{Hardware, PidIdentity, Snapshot};
use tokio::sync::{mpsc, oneshot, watch};
use tokio::task::{JoinError, JoinSet};
use tokio::time::{sleep, timeout, Instant as TokioInstant};

use crate::actor::backend::{
    map_engine_error, map_park_outcome, op_overrun, BoxedFuture, CatchPanic, Hooks, ReplicaBackend,
};
use crate::actor::channel::{Msg, RegCmd, ReplyOwner};
use crate::bounds::{
    end_wait, HOLDER_BEAT, MACHINE_READ_WAIT, OP_DEADLINE, OP_DRAIN_WAIT, PERSIST_WAIT, PID_PROBE_WAIT,
};
use crate::core::state::Core;
use crate::core::transitions::{carried_placement, replica_generation, replica_pid};
use crate::core::types::{
    Card, Effect, Event, Generation, ModelId, OpId, OpKind, OpResult, Outcome, PlacementId, ReplicaId, ReplicaState,
    Reply, SwapNote, TurnId,
};
use crate::registry::{Await, Registry, StartupView};

/// What one select iteration took in, resolved to a decision the loop makes
/// without holding the channel borrows.
enum Inbox {
    /// A report or ending from the unbounded channel.
    Report(Option<Event>),
    /// New work from the bounded channel.
    Work(Option<Msg>),
    /// One effect task ended: the event it reports, or why it died without one
    /// (design.md §3.3: a panicking effect task is caught and reported, never
    /// lost, and never lost quietly either).
    EffectTask(Option<Result<Event, JoinError>>),
    /// The core's next deadline (`Event::Tick`), or the stop drain's bound.
    Timer,
    /// A registration report on the registry channel (rule 12c).
    Reg(Option<RegCmd>),
}

/// The actor's clock. The core measures time in [`std::time::Instant`], but the
/// actor runs on tokio, whose timers a test drives with `tokio::time`. The two
/// are tied here: the actor reads the tokio clock and turns it back into the
/// `std` instant the core is armed against, so advancing `tokio::time` moves
/// the core's `now` and fires the core's deadlines too (design.md §4.1: "the
/// actor's timer is the only clock"; plan task 12a: the test advances
/// `tokio::time`). Against a real runtime the tokio clock is the wall clock, so
/// this is just the wall clock.
pub(crate) struct Clock {
    /// The `std` instant at the tokio moment `tokio_base` was taken.
    std_base: Instant,
    /// The tokio instant the base was taken at.
    tokio_base: TokioInstant,
}

impl Clock {
    pub(crate) fn new() -> Self {
        Self {
            std_base: Instant::now(),
            tokio_base: TokioInstant::now(),
        }
    }

    /// The moment the core is measured at, in its own `std` time.
    pub(crate) fn now(&self) -> Instant {
        self.std_base + TokioInstant::now().saturating_duration_since(self.tokio_base)
    }

    /// How long the tokio clock still has to run before the core instant `at`
    /// arrives: the wait the loop and the op tasks bound on.
    pub(crate) fn until(&self, at: Instant) -> Duration {
        at.saturating_duration_since(self.now())
    }
}

/// One engine op's swap log record (SWAPLOG r1): everything the op's `swap
/// end` line needs, written at the op's `swap start` and kept in
/// [`Actor::swap_log`] until the end line is. The actor's own book, like
/// `pending_reserve`: the core stays pure and never sees the log.
pub(crate) struct SwapLogEntry {
    /// What the op does, for the end line's kind word.
    kind: OpKind,
    /// The model's name, as the `[server] ...` lines say it (`-` where the
    /// core's books do not carry the replica's model).
    model: String,
    /// The replica the op runs on.
    replica: ReplicaId,
    /// The replica's generation at the op's start, as booked in `asked_end`
    /// for an `Unload`/`Evict` (see [`Actor::end_reported_op`]).
    generation: Generation,
    /// The cards both lines list, `[0, 1]` style, `[]` where unknown.
    cards: String,
    /// The swap target both lines say, `-` where no swap under way names
    /// another model. Read at the op's start and carried to the end line.
    target: String,
    /// When the start line was written, on the actor's clock, so a paused
    /// clock test reads the exact duration back.
    started: Instant,
}

/// The kind word the swap log lines say (SWAPLOG r1): one fixed lower-case
/// word per [`OpKind`].
fn swap_kind_word(kind: OpKind) -> &'static str {
    match kind {
        OpKind::Load => "load",
        OpKind::Unload => "unload",
        OpKind::Park => "park",
        OpKind::Evict => "evict",
        OpKind::Sleep => "sleep",
        OpKind::WakeFromSleep => "wake",
    }
}

/// The cards a swap log line lists for `replica` (SWAPLOG r1): the cards of
/// the placement the model stands on (`core.models[..].active` ->
/// `core.placements[..].cards`), else the replica's own `cards`, empty where
/// both are unknown - the `[0, 1]` style of `choice::placed_line`, whose
/// `None` placement says `[]`.
fn swap_cards(core: &Core, replica: ReplicaId) -> String {
    let cards = core
        .replicas
        .get(&replica)
        .and_then(|entry| core.models.get(&entry.model).and_then(|model| model.active))
        .and_then(|placement| core.placements.get(&placement).and_then(|one| one.cards.clone()))
        .or_else(|| core.replicas.get(&replica).and_then(|entry| entry.cards.clone()));
    match cards {
        Some(cards) => cards.iter().map(Card::to_string).collect::<Vec<_>>().join(", "),
        None => String::new(),
    }
}

/// The `<target>` a swap log line says for the op on `model` (SWAPLOG r1):
/// the swap under way's target model's NAME when a swap is in flight and its
/// target is NOT `model` (`/v1/load`-style swaps say the model they load),
/// `-` otherwise.
fn swap_target(core: &Core, model: ModelId) -> String {
    match &core.swap {
        Some(swap) if swap.target != model => core
            .models
            .get(&swap.target)
            .map_or_else(|| "-".to_string(), |entry| entry.name.clone()),
        _ => "-".to_string(),
    }
}

/// The model name a swap log line says for the op on `replica` (SWAPLOG r1):
/// `core.replicas[replica].model`'s name, `-` where the books do not carry
/// the replica or its model.
fn swap_model_name(core: &Core, replica: ReplicaId) -> String {
    core.replicas
        .get(&replica)
        .and_then(|entry| core.models.get(&entry.model))
        .map_or_else(|| "-".to_string(), |entry| entry.name.clone())
}

/// The death note a death line says, or the fallback where the backend
/// knew none. Neither `Event::ProcessExited` nor the seam's `death_note`
/// carries an exit code separately (the backend's note is the rendering of
/// it), so the fallback cannot name one: it says the engine stopped, and
/// the note read at the exit is the one that carries the status in practice.
fn death_note_text(note: Option<String>) -> String {
    note.unwrap_or_else(|| "the engine stopped (exit code unknown)".to_string())
}

/// The router actor: the only writer of the [`Core`] (design.md §3.1). Built
/// by [`crate::actor::handles::Router::spawn`] and consumed by
/// [`Actor::run`].
pub(crate) struct Actor {
    /// The whole router state; this task owns it (`docs/design.md` §3.1).
    pub core: Core,
    /// The actor's clock: tokio's timers, read back as the core's `std` time.
    pub clock: Clock,
    /// One engine per replica (design.md §4.1: one `Backend` instance is one
    /// replica). Shared with the [`crate::actor::handles::RouterHandle`], which
    /// reads it to reach a granted replica's engine; immutable after the spawn,
    /// so a handler reads it without a lock (`docs/design.md` §3.1).
    pub backends: Arc<BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>>>,
    /// The generation each replica's engine runs under, published for the HTTP
    /// layer: a last value, never a lock, the `startup` pattern with this task
    /// as the one writer (`docs/design.md` §3.4). The handler needs it for the
    /// `Lease` it submits and for the `RequestEnded` it reports
    /// (`docs/design.md` §3.2).
    pub generations_tx: watch::Sender<BTreeMap<ReplicaId, Generation>>,
    /// The map last published, so an event that moved no generation does not
    /// wake the readers.
    pub published: BTreeMap<ReplicaId, Generation>,
    /// The machine seam for `Effect::ReadRam` (`docs/design.md` §3.4).
    pub hardware: Option<Arc<dyn Hardware>>,
    /// The kill and persist seams (`Effect::Kill`, `Effect::PersistRamNeeds`).
    pub hooks: Hooks,
    /// New work, bounded (`docs/design.md` §3.3).
    pub cmd_rx: mpsc::Receiver<Msg>,
    /// Reports and endings, unbounded (`docs/design.md` §3.3).
    pub report_rx: mpsc::UnboundedReceiver<Event>,
    /// The actor's own send half: effect tasks clone it; the actor never
    /// sends to its bounded channel.
    pub report_tx: mpsc::UnboundedSender<Event>,
    /// The waiting command channels and their keys.
    pub router: ReplyRouter,
    /// The op effect tasks, each already bounded by its own deadline; the
    /// stop drain waits for these bounded (design.md §3.3). Each yields the
    /// event it reports, so the actor's own reap is the one place an effect's
    /// word reaches the core (design.md §3.1: the actor is the only writer),
    /// and a task that dies without one is seen here rather than at the end.
    pub op_tasks: JoinSet<Event>,
    /// The side tasks that only report (exited watchers, machine reads,
    /// persists): aborted at the end, not waited for.
    pub side_tasks: JoinSet<()>,
    /// Whether the bounded channel is still open.
    pub cmd_open: bool,
    /// `Stop` was handled: drain, then end.
    pub draining: bool,
    /// F11's `stopping`: shared with every [`crate::actor::handles::RouterHandle`],
    /// stored true with the `Stop` for the HTTP layer to read without a lock.
    pub stopping: Arc<AtomicBool>,
    /// The stop drain's bound, armed once at `Stop`.
    pub drain_at: Option<Instant>,
    /// The `Core` hand-off for `stop()`: published with the actor's last act.
    pub stopped_tx: watch::Sender<Option<Arc<Core>>>,
    /// The start-up registry (rule 12c), owned by this task like every other
    /// router state (`docs/design.md` §3.1) - and deliberately not a `Core`
    /// field: the registry's state (slots, waiters) is not core state, and a
    /// waiter is a reply channel, which the pure core never holds. The one
    /// thing a registration owes the core - the model joining its books - goes
    /// through `Core::handle` as an `Event::Registered`, not as a field write.
    /// `None` for a router started without the start-up registry (`Router::spawn`),
    /// which then behaves exactly as before the wiring.
    pub registry: Option<Registry>,
    /// The registration pass's reports, unbounded (`docs/design.md` §3.3: a
    /// reporter never blocks).
    pub reg_rx: mpsc::UnboundedReceiver<RegCmd>,
    /// The registry's last state for the HTTP layer to read: the slots and
    /// their names (the routes' name resolution), the front and the finish
    /// (the start-up 503). A last value, never a lock - the same shape as the
    /// sampler's `Hw` snapshot (§3.4), the actor the one writer. Requests for
    /// a model not registered yet wait on this wake-up, bounded by
    /// `REGISTER_WAIT_S`, in `crates/flowtilla-server/src/routes`.
    pub startup_tx: Option<watch::Sender<StartupView>>,
    /// The commands standing in the registry, keyed by their turn: a held
    /// `Join` or `Load` with its reply channel, re-sent whole when its model
    /// registers and answered with its 503 when the wait runs out (rule 12c,
    /// the handler thread blocked in `Registry.wait`).
    pub reg_waiting: BTreeMap<TurnId, Msg>,
    /// The full launch specs the start-up wiring built (task 12c's), keyed by
    /// `(model, placement)`: what the wiring built from the config
    /// (`LaunchSpec::from_model_spec`), handed in through
    /// [`crate::api::Setup::launch_spec`] (the model-wide spec, `None`) and
    /// [`crate::api::Setup::placement_launch_spec`] (one placement's own, `PL1a`)
    /// before the spawn. A replica's start reads the placement's spec first
    /// where the replica stands on one ([`Actor::launch_spec`]), applying the
    /// replica's own cards only where the stored spec names none (`PL1b`); a
    /// model with no stored spec keeps the name-only spec, exactly as before
    /// the wiring.
    pub launch_specs: BTreeMap<(ModelId, Option<PlacementId>), LaunchSpec>,
    /// When the holder-pid beat next reads (rules R2.3, R2.7): armed while any
    /// hold carries a pid, `None` where no hold does. The actor's own deadline
    /// beside the core's and the registry's, because the beat is a reading of
    /// the machine and the core is pure: it arms no deadline for a process it
    /// cannot read.
    pub holder_beat_at: Option<Instant>,
    /// The VRAM reserves (`Effect::ApplyVramReserve`, task A10) whose engine
    /// was not up yet when the effect ran: Python applies the reserve once the
    /// engine is up (`serve/service.py` L523-527 after a restart, L806-810
    /// after a wake) and keeps the figure while it is not (L581-586: "applied
    /// when the model loads"), so a reserve that rode a start or a wake waits
    /// here until the event that brings the engine up, then goes to the
    /// backend. Actor-local like `published` and `holder_beat_at`: the core
    /// keeps the figure of record in `Core::vram_reserve`; this is only the
    /// wait for an engine.
    pub pending_reserve: BTreeMap<ReplicaId, Option<u64>>,
    /// The ops whose `swap start` line is written and whose `swap end` line
    /// waits for the op's `Event::OpDone` (SWAPLOG r1): keyed by the op's id,
    /// the record removed when the end line is written. Every end path - the
    /// normal end, the engine's error, the panic, the overrun and the
    /// no-backend early report - comes back as that one `OpDone`, so one map
    /// and one writing site cover them all. Actor-local like
    /// `pending_reserve`: the core stays pure and never sees the log.
    pub swap_log: BTreeMap<OpId, SwapLogEntry>,
    /// The op effect tasks' own ids, keyed by the task's `tokio::task::Id`
    /// (SWAPLOG r4): `spawn_op` stores the id of the task it spawns here, and
    /// the op's `Event::OpDone` drops it again when the end line is written. A
    /// task that dies instead of reporting leaves its id here, and a
    /// `JoinError` names exactly one task, so the death is traced back to the op
    /// and its `swap_log` record ended as lost. This is what keys the lost end on
    /// the task's own death rather than on the op leaving the core's table (the
    /// r3 review's finding): an op the core's deadline sweep or a failure path
    /// took out of `core.ops` can still have its live task report the real
    /// result, and that result is the end line - "not in `core.ops`" does not
    /// mean "the task is gone". The no-backend early report spawns no task, so
    /// it has no id here and needs none (its `OpDone` comes through the Report).
    /// Actor-local like `swap_log`: the core stays pure and never sees the log.
    pub swap_task: BTreeMap<tokio::task::Id, OpId>,
    /// Replicas whose engine last ended on its own: the `Event::ProcessExited`
    /// the router did not ask for, with the death note read then (`None`
    /// where the backend knew none). The immediate death line is written
    /// once, when the exit arrives; the next `Load` of the replica reads this
    /// and writes the restart line before it starts. A planned end (an
    /// unload, stop, re-place, park or sleep the router asked for) never
    /// enters here, so it logs no death line. Actor-local like `swap_log`:
    /// the core stays pure and never sees the log.
    pub died: BTreeMap<ReplicaId, Option<String>>,
    /// `(replica, generation)` pairs the actor asked to end with an `Unload`
    /// or `Evict` op: the process's `Event::ProcessExited` may land after
    /// the op's `OpDone` moved the replica to `Cold`, past the state check
    /// that suppresses it while the op runs, so the pair suppresses it
    /// whenever it arrives and leaves with it. A failed op, and one answered
    /// `Ok(NotLoaded)` or `Ok(Already)`, drops its pair instead: the engine
    /// kept running, or never stood, and no `ProcessExited` is owed for it.
    /// Actor-local like `died`.
    pub asked_end: std::collections::BTreeSet<(ReplicaId, Generation)>,
    /// Pids the actor asked to end with an `Effect::Kill` (and
    /// [`Actor::stop_engines`]' last-resort kills): the process's
    /// `Event::ProcessExited` may land after the kill moved the replica to
    /// a state the state check does not suppress (`Cold`, `Stuck`), so a
    /// recorded pid suppresses it whenever it arrives and leaves with it.
    /// Actor-local like `died`.
    pub asked_pids: std::collections::BTreeSet<u32>,
}

impl Actor {
    /// The loop (design.md §3.1): select over the two channels — unbounded
    /// first, `biased`, so a flood of new work cannot starve the reports and
    /// endings the state machine runs on — and the sleep until
    /// `core.next_deadline`, whose expiry is the `Tick`. Every wait in here
    /// is bounded: the timer is a deadline, the channels are non-blocking or
    /// wake on send, and the drain arms its bound once.
    pub(crate) async fn run(mut self) {
        loop {
            // The drain is over when the effect tasks ended: the work the queue
            // held was taken with the `Stop` itself and the door has been closed
            // since, so nothing else can arrive.
            if self.draining && self.op_tasks.is_empty() {
                break;
            }
            let draining = self.draining;
            let core_at = if draining {
                self.drain_at
            } else {
                // A deadline the core armed in the past while its queue went
                // empty says nothing is pending for a `Tick` anymore — the
                // pass failed the turn — and the core has nothing that re-arms
                // it (I7 only promises the worker a wake for a live queue).
                // Park instead of spinning: every later event re-arms the
                // deadline it needs. (Reported, task 12a: the core could clear
                // a stale `next_deadline` when it decides with nothing
                // pending.)
                //
                // An op the sweep still owes is the one thing that *is*
                // pending (the review's A-M2): the sweep rides a `Tick` and
                // nothing else runs it, and an op that overran while the queue
                // was empty is reported to the core as a failed `OpDone` that
                // leaves it in the table for that sweep. Dropping the deadline
                // here parks the actor with the expired op still owed: the
                // engine that overran is never killed and its replica never
                // reaches `Stuck`. Once the `Tick` has taken every expired op
                // there is nothing left to wake for and the park is the honest
                // one, so keeping the deadline while an op is past due cannot
                // spin - the sweep is what ends it.
                //
                // The same holds for the two other owed Ticks that outlive the
                // queue (TM10b-2a round 4): a VRAM wait (its poll and its 15 s
                // bound, `schedule::vram::on_tick`) and a pending totals reset
                // (its sweep, `schedule::sweep_totals_resets`). This loop's
                // select is `biased`, so an event already waiting in the inbox
                // is handled BEFORE a timer that has elapsed, at a `now` past
                // the deadline; the event's own pass re-arms nothing for them
                // on an empty queue, and parking here would leave the wait or
                // the reset with no Tick for good. Each re-arms itself ahead
                // on the Tick this keeps alive, so it cannot spin.
                match self.core.next_deadline {
                    Some(deadline) if deadline <= self.clock.now() && self.core.queue.is_empty() => {
                        let owed = self.core.ops.values().any(|record| record.deadline <= self.clock.now())
                            || !self.core.vram_wait.is_empty()
                            || !self.core.totals_resets.is_empty()
                            // CC1 sleep slice B: an expired idle deadline with a
                            // live engine is owed - the Tick is what runs the idle
                            // check, and the check re-arms while any engine stands
                            // live (`sleep::any_live`), so keeping it cannot spin:
                            // with no engine live the check arms nothing and the
                            // park below is the honest one.
                            || ((self.core.config.idle_sleep.is_some()
                                || self.core.config.idle_unload.is_some())
                                && crate::sleep::any_live(&self.core));
                        owed.then_some(deadline)
                    }
                    deadline => deadline,
                }
            };
            // The earliest held registration wait is a deadline of this loop
            // too, next to the core's: the wait is bounded (rule 12c, the
            // Python's `cv.wait_for(REGISTER_WAIT_S)`) and nothing else wakes
            // for it.
            let reg_at = (!draining)
                .then(|| self.registry.as_ref().and_then(Registry::next_wait_deadline))
                .flatten();
            // The holder-pid beat's own deadline (rules R2.3, R2.7): while any
            // hold carries a pid the actor re-reads those pids at `HOLDER_BEAT`,
            // which is the beat the Python's worker pass bounds its wait at and
            // its `_reap_holds` rides. The core arms no deadline for a process it
            // cannot read, so the beat is the actor's, beside the core's.
            let beat_at = if draining { None } else { self.holder_beat_at };
            let at = [core_at, reg_at, beat_at].into_iter().flatten().min();
            // The tokio wait to the armed instant, or a park where there is
            // none; the two `select` guards keep exactly one timer branch live.
            let remaining = at.map_or(Duration::MAX, |deadline| self.clock.until(deadline));
            let inbox = {
                let Self {
                    report_rx,
                    reg_rx,
                    cmd_rx,
                    cmd_open,
                    op_tasks,
                    ..
                } = &mut self;
                tokio::select! { biased;
                    report = report_rx.recv() => Inbox::Report(report),
                    // An effect task's report rides the same priority as the
                    // unbounded channel's: it ends something, and a flood of
                    // new work must not starve it (design.md §3.3).
                    done = op_tasks.join_next(), if !op_tasks.is_empty() => Inbox::EffectTask(done),
                    // A registration report unblocks waiting requests, so it
                    // is a report too: it goes ahead of the flood of new work.
                    // The guard keeps a closed channel (every handle dropped,
                    // which also asks for the stop) out of the select rather
                    // than spinning on its `None`.
                    reg = reg_rx.recv(), if !reg_rx.is_closed() => Inbox::Reg(reg),
                    msg = cmd_rx.recv(), if *cmd_open => Inbox::Work(msg),
                    () = sleep(remaining), if at.is_some() => Inbox::Timer,
                    () = std::future::pending::<()>(), if at.is_none() => Inbox::Timer,
                }
            };
            match inbox {
                // A report from the unbounded channel and an effect task's own
                // completion are the same thing to the core: an event with no
                // command waiting behind it.
                Inbox::Report(Some(event)) | Inbox::EffectTask(Some(Ok(event))) => self.on_event(event, None, None),
                Inbox::Report(None) => break,
                Inbox::Work(Some(Msg { event, waiter, owner })) => self.on_event(event, waiter, Some(owner)),
                Inbox::Work(None) => self.cmd_open = false,
                // The stop drain aborted it: it was still running when the
                // bound ran out, and that bound already reported it failed.
                Inbox::EffectTask(Some(Err(err))) if err.is_cancelled() => {
                    // SWAPLOG r4: the aborted task's op gets its end line
                    // (`aborted: ...`), keyed on the task's own death.
                    self.end_lost_task(&err, self.clock.now());
                }
                Inbox::EffectTask(Some(Err(err))) => {
                    // design.md §3.3's JoinSet half: an effect task that died
                    // without reporting. This is a worker error (F5), and the
                    // core is driven only through `Core::handle` (task A5 - the
                    // guard used to be a side door the actor called with a
                    // mutable core), so the death is reported as
                    // `Event::WorkerError`: the guard logs it (rate-limited),
                    // releases the swap under way so it cannot answer busy for
                    // ever, deals with the head the way a failed load is dealt
                    // with, and arms the backoff on the next pass. The op it ran
                    // stays in the core's table, and that table's own deadline is
                    // what takes the replica out of it (§4.1), so the state cannot
                    // hang on a task that no longer exists - but the death stays
                    // loud and the router serves on.
                    tracing::error!("an effect task died without reporting its op: {err}");
                    let head = self
                        .core
                        .queue
                        .front()
                        .and_then(|turn| self.core.turns.get(turn))
                        .map(|entry| entry.model);
                    let error = Outcome::EngineStuck {
                        message: format!("an effect task died without reporting its op: {err}"),
                    };
                    // SWAPLOG r4: the dead task's op gets its end line
                    // (`lost: ...`), keyed on the task's own death, before the
                    // core is driven - a restart the worker error earns starts a
                    // fresh op, and its start line must follow this end.
                    self.end_lost_task(&err, self.clock.now());
                    self.on_event(Event::WorkerError { head, error }, None, None);
                }
                Inbox::EffectTask(None) => {}
                Inbox::Timer => {
                    if draining {
                        break;
                    }
                    let now = self.clock.now();
                    // The holder-pid beat (rules R2.3, R2.7): the pids the holds
                    // carry are read again, and the one that is gone is reported.
                    if self.holder_beat_at.is_some_and(|at| at <= now) {
                        self.holder_beat_at = None;
                        self.read_holders();
                    }
                    // The core's next deadline (design.md §4.1: "the actor's
                    // timer is the only clock").
                    self.on_event(Event::Tick, None, None);
                    self.tick_registry();
                }
                // A registration report moves the registry and wakes its waits.
                Inbox::Reg(Some(cmd)) => self.on_reg_cmd(cmd),
                // The registration pass's sender went away with the last
                // handle - which is the stop's own doing; nothing more reports
                // and the published view stands as it was.
                Inbox::Reg(None) => tracing::debug!("the registration channel ended; the start-up view stands"),
            }
        }
        self.finish().await;
    }

    /// An engine process ended on its own: say so at once, before the core
    /// moves the replica on (Python notices a death only at the next request
    /// or load, so this line is beyond Python; the restart line of the next
    /// `Load` is the Python one). A planned end - the replica is `Unloading`,
    /// `Exiting`, `Killing`, `Parking` or `Sleeping`, a stop is under way, or
    /// the actor asked for the pid with an `Effect::Kill` - logs nothing: the
    /// router asked for it. A death while `Loading` is the load's own
    /// failure, which the load path already reports, so it logs nothing
    /// either: only an engine that had run (`Resident`, `Parked`, `Asleep`
    /// or `Waking`) is recorded as `died` and said so. The replica is
    /// recorded once, so a second report of the same exit stays silent too.
    fn log_unplanned_exit(&mut self, pid: u32, generation: Generation) {
        if self.draining || self.stopping.load(Ordering::SeqCst) {
            return;
        }
        if self.asked_pids.remove(&pid) {
            // Asked for with an `Effect::Kill` (or a stop's own kill):
            // planned, however late the exit report lands.
            return;
        }
        let Some(replica) = self
            .core
            .replicas
            .iter()
            .find_map(|(id, entry)| {
                (replica_pid(&entry.state) == Some(pid) && replica_generation(&entry.state) == Some(generation))
                    .then_some(*id)
            })
            .or_else(|| {
                self.core
                    .pids
                    .iter()
                    .find(|(_, tree)| tree.contains(&pid))
                    .map(|(id, _)| *id)
            })
        else {
            return;
        };
        if let Some(tree) = self.core.pids.get(&replica) {
            let recorded: Vec<u32> = tree
                .iter()
                .copied()
                .filter(|tree_pid| self.asked_pids.contains(tree_pid))
                .collect();
            if !recorded.is_empty() {
                for tree_pid in recorded {
                    self.asked_pids.remove(&tree_pid);
                }
                // A pid in the replica's tree was asked for with a kill:
                // planned, however late the exit report lands.
                return;
            }
        }
        if self.died.contains_key(&replica) {
            return;
        }
        if self.asked_end.remove(&(replica, generation)) {
            // Asked for with an `Unload` or `Evict`: planned, however late
            // the exit report lands.
            return;
        }
        if matches!(
            self.core.replicas.get(&replica).map(|entry| &entry.state),
            Some(
                ReplicaState::Unloading { .. }
                    | ReplicaState::Exiting { .. }
                    | ReplicaState::Killing { .. }
                    | ReplicaState::Parking { .. }
                    | ReplicaState::Sleeping { .. }
            )
        ) {
            return;
        }
        if !matches!(
            self.core.replicas.get(&replica).map(|entry| &entry.state),
            Some(
                ReplicaState::Resident { .. }
                    | ReplicaState::Parked { .. }
                    | ReplicaState::Asleep { .. }
                    | ReplicaState::Waking { .. }
            )
        ) {
            // Never ready: a death while `Loading` is the load's own
            // failure, which the load path already reports - no immediate
            // line and no `died` for the next load's restart line.
            return;
        }
        let backend = self.backends.get(&replica).cloned();
        let note = backend.as_deref().and_then(ReplicaBackend::backend_death_note);
        let path = backend.as_deref().and_then(ReplicaBackend::log_path);
        self.died.insert(replica, note.clone());
        let model = swap_model_name(&self.core, replica);
        let note = death_note_text(note);
        if let Some(path) = path {
            tracing::warn!(
                "[server] warning: {model}: its engine ended: {note} (the next request restarts it, log {})",
                path.display()
            );
        } else {
            tracing::warn!("[server] warning: {model}: its engine ended: {note} (the next request restarts it)");
        }
    }

    /// A load of an engine that ended by itself: Python's restart branch
    /// (`serve/service_load.py::ServiceLoad.load`) says why before it
    /// restarts, and the restart follows at once. A replica with no
    /// recorded death - a first load, or a planned end - says nothing.
    fn log_restart_if_died(&mut self, replica: ReplicaId) {
        let Some(note) = self.died.remove(&replica) else {
            return;
        };
        let backend = self.backends.get(&replica);
        let note = note.or_else(|| backend.and_then(|backend| backend.backend_death_note()));
        let path = backend.and_then(|backend| backend.log_path());
        let note = death_note_text(note);
        if let Some(path) = path {
            tracing::warn!("[server] warning: {note}, restarting it, log {}", path.display());
        } else {
            tracing::warn!("[server] warning: {note}, restarting it");
        }
    }

    /// One event through the core, then its effects (design.md §3.1: "a
    /// check and the action it guards are one step").
    fn on_event(&mut self, event: Event, waiter: Option<oneshot::Sender<Reply>>, owner: Option<ReplyOwner>) {
        if let Event::ProcessExited { pid, generation } = &event {
            self.log_unplanned_exit(*pid, *generation);
        }
        let now = self.clock.now();
        // SWAPLOG r1: the one place every op's end is seen. The normal end,
        // the engine's error, the panic, the overrun and the no-backend early
        // report all come back as this op's `Event::OpDone`, so the end line
        // is written here and nowhere else, and the record leaves the map
        // with it - one start, one end, per op. The duration is the actor's
        // clock's, so a paused-clock test reads the exact seconds back.
        // SWAPLOG r5: the writing is factored into `end_reported_op`, which the
        // stop drain's post-abort reap calls too, so a task that had already
        // reported when the bound ran out still ends its start.
        if let Event::OpDone { op, result } = &event {
            self.end_reported_op(*op, result, now);
        }
        if matches!(event, Event::Stop) && !self.draining {
            // F11: the core records the stop; the actor drains its effect
            // tasks bounded and ends (docs/design.md §3.3).
            self.draining = true;
            // F11's `stopping = True`, published for the HTTP layer (the restart hint, serve/handler.py 449-451)
            self.stopping.store(true, Ordering::Release);
            self.drain_at = Some(now + OP_DRAIN_WAIT);
            // F11's first word is `stopping = True`: from here the actor takes
            // no new work. What the queue already holds is taken first - a
            // request that arrived before the stop is one the stopping server
            // still has to answer, and the core answers it with F11's own error
            // (`crate::schedule::on_join`: "the server is stopping") rather than
            // with a dropped channel - and only then is the door closed, so a
            // later send is refused at once instead of queued behind a shutdown
            // that will never run it. The drain of the queue is bounded by the
            // queue's own capacity, and the loop takes no work after it.
            let mut already_queued = Vec::new();
            while let Ok(msg) = self.cmd_rx.try_recv() {
                already_queued.push(msg);
            }
            self.cmd_rx.close();
            self.cmd_open = false;
            for Msg { event, waiter, owner } in already_queued {
                self.on_event(event, waiter, Some(owner));
            }
        }
        let owner = owner.unwrap_or(ReplyOwner::None);
        // The registry's gate stands between the handler's command and the
        // core (rule 12c, `Router.await_model`): a `Join` or `Load` naming a
        // model the core does not have yet never reaches `Core::handle` -
        // the core only ever sees the `Join` of a registered model - but
        // stands in the registry or is answered there.
        if let Some((turn, answer)) = self.gate(&event, now) {
            match answer {
                Await::Held => {
                    // design.md §3.2's rule for a turn that leaves while
                    // something waits on it still holds: the parked `Msg`
                    // keeps its own channel, and a `Leave` in the queue while
                    // it stands tombstones the turn - the re-sent `Join` then
                    // finds the tombstone and answers itself gone.
                    self.reg_waiting.insert(turn, Msg { event, waiter, owner });
                    return;
                }
                Await::Proceed { .. } => {
                    // The slot registered while the gate looked: the command
                    // goes on below, the core knows its model by now.
                }
                // The start-up 503, the refused model's reason (both
                // `Outcome::ModelUnavailable`, `Await::reply`), or nothing at
                // all - `Unknown`, whose closed channel the HTTP layer answers
                // as its 404.
                answer @ (Await::Starting { .. } | Await::Failed { .. } | Await::Unknown) => {
                    if let Some(Effect::Reply(reply)) = answer.reply() {
                        if let Some(tx) = waiter {
                            let _ = tx.send(reply);
                        }
                    }
                    return;
                }
            }
        }
        self.router.begin(waiter, owner);
        let effects = self.core.handle(event, now);
        self.publish_generations();
        for effect in effects {
            self.run_effect(effect, now);
        }
        // A reserve that waited for its engine (task A10) goes with the event
        // that brought the engine up: this one, if it did.
        self.flush_pending_reserve();
        self.router.end_event(&self.core, owner);
        // A hold that carries a pid is watched from now on (rules R2.3, R2.7),
        // and one that lost its pid or was released stops the watch.
        self.refresh_holder_beat(now);
    }

    /// SWAPLOG r5: the end line of an op that reported - the writing factored
    /// out of [`Actor::on_event`]'s `Event::OpDone` arm, so the stop drain's
    /// post-abort reap can end a task that had already reported when the bound
    /// ran out (its `Ok(Event::OpDone)` was joined there and dropped, leaving
    /// the start without an end). The normal end, the engine's error, the
    /// panic, the overrun and the no-backend early report all come back as this
    /// op's `Event::OpDone`, so this is the one writing site: the record leaves
    /// `swap_log` with the line, one start and one end per op, and the op's
    /// task-id leaves `swap_task` (SWAPLOG r4: the task ended and reported, so
    /// it is never seen as lost). The duration is the actor's clock's, so a
    /// paused-clock test reads the exact seconds back. A late report for an op
    /// whose record is already gone writes nothing and drops the task-id
    /// mapping, which is a no-op: the map went with the record.
    fn end_reported_op(&mut self, op: OpId, result: &Result<OpResult, Outcome>, now: Instant) {
        if let Some(entry) = self.swap_log.remove(&op) {
            if matches!(entry.kind, OpKind::Unload | OpKind::Evict) && !matches!(result, Ok(OpResult::Done)) {
                // Only a `Done` end is owed a `ProcessExited` to consume
                // the booking. A failed end left the engine running, and a
                // `NotLoaded`/`Already` end never stood: either way its
                // later exit is unasked, so drop the booking now or it
                // would silence that exit as planned forever.
                self.asked_end.remove(&(entry.replica, entry.generation));
            }
            let after = now.saturating_duration_since(entry.started).as_secs_f64();
            match result {
                Ok(_) => tracing::info!(
                    target: "flowtilla::swap",
                    event = "end",
                    op = op.0,
                    kind = swap_kind_word(entry.kind),
                    model = %entry.model,
                    replica = entry.replica.0,
                    cards = %entry.cards,
                    for_model = %entry.target,
                    duration_s = after,
                    result = "ok",
                    "swap end: {} {} replica {} cards [{}] for {} after {:.1} s: ok",
                    swap_kind_word(entry.kind),
                    entry.model,
                    entry.replica.0,
                    entry.cards,
                    entry.target,
                    after,
                ),
                Err(outcome) => tracing::info!(
                    target: "flowtilla::swap",
                    event = "end",
                    op = op.0,
                    kind = swap_kind_word(entry.kind),
                    model = %entry.model,
                    replica = entry.replica.0,
                    cards = %entry.cards,
                    for_model = %entry.target,
                    duration_s = after,
                    result = "failed",
                    error = %outcome,
                    "swap end: {} {} replica {} cards [{}] for {} after {:.1} s: failed: {outcome}",
                    swap_kind_word(entry.kind),
                    entry.model,
                    entry.replica.0,
                    entry.cards,
                    entry.target,
                    after,
                ),
            }
        }
        // SWAPLOG r4: the op's task ended and reported, so it is never seen as
        // lost - drop its id from the task-id map. (A late `OpDone` for an op
        // whose record is already gone writes nothing above, and drops the
        // mapping here too, which is a no-op: the map went with the record.)
        self.swap_task.retain(|_task, task_op| *task_op != op);
    }

    /// SWAPLOG r4: the end of an op whose effect task died without reporting -
    /// the one place a `JoinError` is turned into a swap end line. The task's
    /// own id names the op (`swap_task`), so the lost end is keyed on the task's
    /// death, not on the op leaving the core's table: an op the core's deadline
    /// sweep or a failure path took out of `core.ops` while its task was still
    /// running is NOT lost here - the task will still report the real result,
    /// and that `OpDone` writes the end (the r3 review's finding: "not in
    /// `core.ops`" does not mean "the task is gone"). Only a task that actually
    /// died (a `JoinError`, cancelled or not) reaches this. If the op still has
    /// a `swap_log` record, the record and the task-id mapping leave together
    /// and one end event is written, shaped exactly like the failed end above -
    /// same target, same fields, `result = "failed"` - with the death's error:
    /// `lost: ...` for a task that died on its own, `aborted: ...` for one the
    /// shutdown aborted. An op whose record is already gone (its `OpDone` was
    /// handled, or an earlier death ended it) writes nothing.
    fn end_lost_task(&mut self, err: &JoinError, now: Instant) {
        let Some(op) = self.swap_task.get(&err.id()).copied() else {
            return;
        };
        // SWAPLOG r5: the mapping leaves with the lookup, before the record's
        // early return - a task-id mapping never outlives the record it names,
        // so an op already ended leaves no stale id behind.
        self.swap_task.remove(&err.id());
        let Some(entry) = self.swap_log.remove(&op) else {
            return;
        };
        let error = if err.is_cancelled() {
            "aborted: the op's task was aborted at shutdown".to_string()
        } else {
            format!("lost: the op's task died without a report: {err}")
        };
        let after = now.saturating_duration_since(entry.started).as_secs_f64();
        tracing::info!(
            target: "flowtilla::swap",
            event = "end",
            op = op.0,
            kind = swap_kind_word(entry.kind),
            model = %entry.model,
            replica = entry.replica.0,
            cards = %entry.cards,
            for_model = %entry.target,
            duration_s = after,
            result = "failed",
            error = %error,
            "swap end: {} {} replica {} cards [{}] for {} after {:.1} s: failed: {error}",
            swap_kind_word(entry.kind),
            entry.model,
            entry.replica.0,
            entry.cards,
            entry.target,
            after,
        );
    }

    /// Hand the HTTP layer the generation each replica's engine runs under,
    /// when an event moved one (`docs/design.md` §3.4: a last value, never a
    /// lock, this task the one writer). The handler reads it to build the
    /// `Lease` it submits and the `RequestEnded` it reports
    /// (`docs/design.md` §3.2).
    fn publish_generations(&mut self) {
        let mut next: BTreeMap<ReplicaId, Generation> = BTreeMap::new();
        for (replica, entry) in &self.core.replicas {
            if let Some(generation) = replica_generation(&entry.state) {
                next.insert(*replica, generation);
            }
        }
        if next != self.published {
            self.published = next.clone();
            let _ = self.generations_tx.send(next);
        }
    }

    /// The generation every replica's engine runs under, as the core holds it
    /// at the spawn: the seed of the map the actor publishes, read by the
    /// `RouterHandle` before the loop has run once.
    pub(crate) fn seed_generations(core: &Core) -> BTreeMap<ReplicaId, Generation> {
        let mut map: BTreeMap<ReplicaId, Generation> = BTreeMap::new();
        for (replica, entry) in &core.replicas {
            if let Some(generation) = replica_generation(&entry.state) {
                map.insert(*replica, generation);
            }
        }
        map
    }

    /// The model and turn a command names when the start-up registry gates
    /// it: a request's `Join` and the `/v1/load`'s `Load` both need a
    /// registered model (rule 12c, `await_model` on those routes); every
    /// other command answers on its own books.
    fn gated_model(event: &Event) -> Option<(ModelId, TurnId)> {
        if let Event::Join(join) = event {
            return Some((join.model, join.turn));
        }
        if let Event::Load(load) = event {
            return Some((load.model, load.turn));
        }
        None
    }

    /// The gate's look (rule 12c): the command of a model the core has, or
    /// a router without the registry, or a command that is not gated, goes
    /// on untouched - `None`. Everything else runs the first round of the
    /// Python's `Registry.wait`: the answer now, or the request parked.
    fn gate(&mut self, event: &Event, now: Instant) -> Option<(TurnId, Await)> {
        let (model, turn) = Self::gated_model(event)?;
        let answer = {
            let registry = self.registry.as_mut()?;
            if self.core.models.contains_key(&model) {
                return None;
            }
            registry.await_model_id(model, turn, now)
        };
        self.publish_startup();
        Some((turn, answer))
    }

    /// One registration report: the registry moves, and the first model
    /// registered joins the core's books through an `Event::Registered` - the
    /// actor-side half of `add_service` (`ready` hands over the Service's names,
    /// the entry's replicas are the start-up wiring's, phase 2). The actor is the
    /// `Core`'s only writer, never a writer of its fields: the registration goes
    /// through `Core::handle` (`docs/design.md` §3.1), so the invariant checker
    /// runs over the model it took. The event is handled before the parked
    /// requests are woken, so a re-sent `Join` finds its model already in the
    /// books (rule 12c).
    fn on_reg_cmd(&mut self, cmd: RegCmd) {
        let Some(registry) = &mut self.registry else {
            tracing::error!("a registration report arrived on a router started without the start-up registry");
            return;
        };
        let (answers, registered) = match cmd {
            RegCmd::Ready { index, checked } => {
                let name = checked.model.clone();
                let answers = registry.ready(index, checked);
                // The slot's reserved id is what the model stands under in the
                // core; `ready` renamed the slot to the Service's own name.
                let registered = registry.slots().get(index).map(|slot| (slot.model, name));
                (answers, registered)
            }
            RegCmd::Failed { index, why } => (registry.failed(index, &why), None),
            RegCmd::Finish => (registry.finish(), None),
            RegCmd::Abort { why } => (registry.abort(&why), None),
        };
        if let Some((model, name)) = registered {
            self.on_event(Event::Registered { model, name }, None, None);
        }
        self.publish_startup();
        self.resolve_reg(answers);
    }

    /// The waits whose `REGISTER_WAIT_S` ran out answer with the start-up 503
    /// (rule 12c, `Registry.tick` - the Python's condition-variable timeout),
    /// with the core's `Tick` in the same loop step.
    fn tick_registry(&mut self) {
        let now = self.clock.now();
        let answers = match self.registry.as_mut() {
            Some(registry) => registry.tick(now),
            None => return,
        };
        if !answers.is_empty() {
            self.publish_startup();
        }
        self.resolve_reg(answers);
    }

    /// The answers the registry gave for the parked requests: the ones whose
    /// model registered go on through the gate into the core, the rest are
    /// answered on their own channels - the 503s of `Await::reply`, or, for
    /// `Unknown`, the closed channel the HTTP layer answers as its 404.
    fn resolve_reg(&mut self, answers: Vec<(TurnId, Await)>) {
        for (turn, answer) in answers {
            let Some(Msg { event, waiter, owner }) = self.reg_waiting.remove(&turn) else {
                continue;
            };
            match answer {
                Await::Proceed { .. } => self.on_event(event, waiter, Some(owner)),
                Await::Held => {}
                answer @ (Await::Starting { .. } | Await::Failed { .. } | Await::Unknown) => {
                    if let Some(Effect::Reply(reply)) = answer.reply() {
                        if let Some(tx) = waiter {
                            let _ = tx.send(reply);
                        }
                    }
                }
            }
        }
    }

    /// Hand the registry's state to the HTTP readers: a last value, never a
    /// lock, the sampler's snapshot pattern with this task as the one writer
    /// (`docs/design.md` §3.4). No reader left listening is no error.
    fn publish_startup(&mut self) {
        if let (Some(registry), Some(tx)) = (&self.registry, &self.startup_tx) {
            let _ = tx.send(registry.view());
        }
    }

    /// One effect of the core, run now or handed to a bounded task.
    fn run_effect(&mut self, effect: Effect, now: Instant) {
        match effect {
            Effect::Reply(reply) => {
                if let Some(turn) = self.router.route(&reply) {
                    // design.md §3.2: "a grant whose reply cannot be
                    // delivered (the receiver is gone) is treated as that
                    // turn's leave at once".
                    let _ = self.report_tx.send(Event::Leave(turn));
                }
            }
            Effect::StartOp {
                op,
                replica,
                kind,
                credit_mib: _credit_mib,
            } => self.spawn_op(op, replica, kind, now),
            Effect::Kill { pid } => {
                // design.md §4.1: "only the actor kills". The hook must not
                // block the loop: a signal send does not.
                self.asked_pids.insert(pid);
                tracing::info!("ending process {pid} on the core's word");
                self.hooks.kill.kill(pid);
            }
            Effect::PersistRamNeeds => self.spawn_persist(),
            Effect::ReadRam => self.spawn_machine_read(now),
            Effect::PidProbe { identity, deadline } => self.spawn_pid_probe(identity, deadline, now),
            Effect::ApplyVramReserve { replica, reserve_mib } => self.apply_vram_reserve(replica, reserve_mib),
            Effect::Log { line } => tracing::warn!("router: {line}"),
            Effect::SwapNote(note) => log_swap_note(&note),
            Effect::RequestAccounted {
                model,
                number,
                generation,
                summary,
            } => self.hooks.accounting.accounted(&model, number, generation, &summary),
            Effect::TotalsReset { model, ticket } => self.hooks.accounting.totals_reset(&model, ticket),
        }
    }

    /// `Effect::ApplyVramReserve` (task A10): the machine's VRAM reserve onto
    /// the replica's engine. Python applies the reserve once the engine is up -
    /// after `engine.restart` returned (`serve/service.py` L523-527) and after
    /// `engine.wake` succeeded (L806-810) - and keeps the figure while the
    /// engine is not up, applying it when the model loads (L581-586). So an
    /// engine that is up takes it now, and one that is coming up waits in
    /// [`Actor::pending_reserve`] until the event that brings it up flushes it.
    fn apply_vram_reserve(&mut self, replica: ReplicaId, reserve_mib: Option<u64>) {
        let up = matches!(
            self.core.replicas.get(&replica).map(|entry| &entry.state),
            Some(ReplicaState::Resident { .. })
        );
        if up {
            self.push_vram_reserve(replica, reserve_mib);
        } else {
            // A new figure replaces the pending one; `None` removes it, so
            // nothing is sent when the engine comes up (Python re-applies
            // nothing for None).
            match reserve_mib {
                Some(_) => {
                    self.pending_reserve.insert(replica, reserve_mib);
                }
                None => {
                    self.pending_reserve.remove(&replica);
                }
            }
        }
    }

    /// The reserve onto the replica's engine, on a bounded side task: the
    /// engine's own VRAM command may take its time (`ProcessEngine.vram`'s
    /// `timeout = 120.0`, `serve/engine/process.py` L778, the bound of
    /// [`ENGINE_OP_S`](flowtilla_engine::bounds::ENGINE_OP_S)), so the loop is
    /// not held for it. Every answer is logged and gone over - an
    /// `Unsupported` engine is the Python's engine without the `vram` method,
    /// which `serve/service.py` skips (L523, L534, L806), and a failed apply is
    /// Python's warning line (L526-527, L809-810); neither is fatal. Every
    /// outcome reports `Event::VramApplied` so the core's gate can open.
    fn push_vram_reserve(&mut self, replica: ReplicaId, reserve_mib: Option<u64>) {
        let Some(backend) = self.backends.get(&replica).cloned() else {
            tracing::warn!("replica {replica:?} has no backend; the VRAM reserve of {reserve_mib:?} was not applied");
            let tx = self.report_tx.clone();
            self.side_tasks.spawn(async move {
                let _ = tx.send(Event::VramApplied { replica });
            });
            return;
        };
        let tx = self.report_tx.clone();
        let bound = Duration::from_secs(flowtilla_engine::bounds::ENGINE_OP_S);
        self.side_tasks.spawn(async move {
            match timeout(bound, backend.vram_op(reserve_mib)).await {
                Ok(Ok(())) => {
                    tracing::info!("the engine of replica {replica:?} keeps {reserve_mib:?} of VRAM free");
                }
                Ok(Err(flowtilla_engine::outcome::EngineError::Unsupported(_))) => {
                    tracing::debug!(
                        "the engine of replica {replica:?} cannot resize its VRAM; the reserve of {reserve_mib:?} is not applied"
                    );
                }
                Ok(Err(error)) => {
                    tracing::warn!(
                        "the VRAM reserve of {reserve_mib:?} of replica {replica:?} was not applied ({error})"
                    );
                }
                Err(_overrun) => {
                    tracing::warn!(
                        "the VRAM reserve of replica {replica:?} overran its bound; the router carries on"
                    );
                }
            }
            // Every outcome reports: the core's gate opens only on this.
            let _ = tx.send(Event::VramApplied { replica });
        });
    }

    /// The pending reserves (task A10) whose engine came up: called after every
    /// event, so the reserve rides the event that made the replica `Resident`
    /// (a load's `OpDone`, a wake's answer) and goes to the backend at once. An
    /// entry whose replica left for a state a load cannot open on - a failed
    /// load's `Cold`, or the dying `Exiting`, `Killing` or `Stuck` - is dropped
    /// here instead: the figure waits for an engine that start never brings up,
    /// and a stale one must never ride a later, unrelated event - the later
    /// start that does bring an engine up emits its own `ApplyVramReserve` with
    /// its `StartOp`.
    fn flush_pending_reserve(&mut self) {
        if self.pending_reserve.is_empty() {
            return;
        }
        let gone: Vec<ReplicaId> = self
            .pending_reserve
            .iter()
            .filter(|(replica, _)| {
                matches!(
                    self.core.replicas.get(replica).map(|entry| &entry.state),
                    Some(
                        ReplicaState::Cold
                            | ReplicaState::Exiting { .. }
                            | ReplicaState::Killing { .. }
                            | ReplicaState::Stuck { .. }
                    )
                )
            })
            .map(|(replica, _)| *replica)
            .collect();
        for replica in gone {
            self.pending_reserve.remove(&replica);
        }
        let ready: Vec<(ReplicaId, Option<u64>)> = self
            .pending_reserve
            .iter()
            .filter(|(replica, _)| {
                matches!(
                    self.core.replicas.get(replica).map(|entry| &entry.state),
                    Some(ReplicaState::Resident { .. })
                )
            })
            .map(|(replica, reserve_mib)| (*replica, *reserve_mib))
            .collect();
        for (replica, reserve_mib) in ready {
            self.pending_reserve.remove(&replica);
            self.push_vram_reserve(replica, reserve_mib);
        }
    }

    /// `Effect::PidProbe`: read a holder's pid on a bounded blocking task and
    /// report it as [`Event::PidLiveness`] (rule R2.2 step 6, R2.7). The reading
    /// is the machine seam's ([`Hardware::pid_identity`], whose identity is the
    /// pid plus the start time of `/proc/<pid>/stat` field 22), so a test runs
    /// the whole path on a fake.
    ///
    /// A reading that cannot be had - no seam, an error, or the bound running
    /// out - is the Python's unreadable pid: alive, so the reservation is left
    /// alone (`_holder_alive`'s `OSError` arm, `serve/router.py` L147-152). A pid
    /// the reader says is gone answers `alive: false`, which refuses the reserve
    /// that parked on it and reaps every hold of that process (R2.7).
    fn spawn_pid_probe(&mut self, identity: PidIdentity, deadline: Instant, now: Instant) {
        let hardware = self.hardware.clone();
        let tx = self.report_tx.clone();
        let read = move || hardware.as_ref().and_then(|hw| hw.pid_identity(identity.pid).ok());
        self.side_tasks.spawn(async move {
            // The bound is the one the core armed with the effect; `saturating`
            // keeps a deadline already past a zero wait, which answers at once
            // rather than never.
            let until = deadline.saturating_duration_since(now);
            let reading = match timeout(until, tokio::task::spawn_blocking(read)).await {
                Ok(Ok(reading)) => reading,
                Ok(Err(_died)) => {
                    tracing::error!("the pid probe's reading task died; the pid is taken as living");
                    None
                }
                Err(_overrun) => {
                    tracing::debug!("the pid probe for {} overran its bound", identity.pid);
                    None
                }
            };
            let (alive, confirmed) = match reading {
                // The process is there: its start time confirms the identity.
                Some(Some(read)) => (true, read),
                // The reader says the pid is gone.
                Some(None) => (false, identity),
                // No seam, no reading, or no time left: the unreadable pid. It
                // is taken as alive (the Python's `OSError` arm), but it is not
                // "none" either: it gets the unverifiable marker so the drain
                // gate lets the hold through while it is still watched by pid
                // (`holds::reap::UNVERIFIABLE_START`; the review's MEDIUM 3).
                None => (
                    true,
                    PidIdentity {
                        pid: identity.pid,
                        start_time_ticks: crate::holds::UNVERIFIABLE_START,
                    },
                ),
            };
            let _ = tx.send(Event::PidLiveness {
                identity: confirmed,
                alive,
            });
        });
    }

    /// The holder-pid beat (rules R2.3, R2.7): read every pid a hold carries and
    /// report the process that is gone - one the reader can no longer find, or
    /// one whose start time moved, which is another process in the same pid
    /// (M2). The report names the identity the hold was stamped with, so the reap
    /// follows the process that died and not the one that moved in
    /// (`holds::on_holder_exited`, R2.7).
    ///
    /// An unreadable pid is left alone, as `_holder_alive` leaves an `OSError`
    /// alone, and a hold whose identity was never read (`start_time_ticks` 0)
    /// matches any reading of its pid, as [`crate::holds::reap::identity_matches`]
    /// reads it.
    fn read_holders(&mut self) {
        let mut recorded: Vec<PidIdentity> = self.core.holds.values().filter_map(|hold| hold.pid).collect();
        // Waiting placed reserves watch their pid too (P6.10 slice 1):
        // unverified, as the booking records them.
        recorded.extend(self.core.pending_places.iter().filter_map(|pending| {
            pending.place.pid.map(|pid| PidIdentity {
                pid,
                start_time_ticks: 0,
            })
        }));
        if recorded.is_empty() {
            return;
        }
        let hardware = self.hardware.clone();
        let tx = self.report_tx.clone();
        let read = move || {
            let Some(hardware) = hardware.as_ref() else {
                return Vec::new();
            };
            let mut gone = Vec::new();
            for identity in recorded {
                // `Ok(None)` is a pid the reader can no longer find: gone. `Err`
                // is a reading that failed, which `_holder_alive` leaves alone
                // (`serve/router.py` L147-152).
                let found = match hardware.pid_identity(identity.pid) {
                    Ok(found) => found,
                    Err(why) => {
                        tracing::debug!("the holder-pid beat could not read pid {}: {why}", identity.pid);
                        continue;
                    }
                };
                let Some(found) = found else {
                    gone.push(identity);
                    continue;
                };
                // A start time that moved is another process in the same pid: the
                // one the hold stamped is gone too (M2). An identity that was
                // never read (`start_time_ticks` 0), and an unreadable one
                // ([`crate::holds::reap::UNVERIFIABLE_START`]), match any start
                // time - they are reaped only when the pid itself is gone, as
                // `holds::reap::identity_matches` reads it.
                if identity.start_time_ticks != 0
                    && !crate::holds::is_unverifiable(identity.start_time_ticks)
                    && found.start_time_ticks != identity.start_time_ticks
                {
                    gone.push(identity);
                }
            }
            gone
        };
        self.side_tasks.spawn(async move {
            match timeout(PID_PROBE_WAIT, tokio::task::spawn_blocking(read)).await {
                Ok(Ok(gone)) => {
                    for identity in gone {
                        let _ = tx.send(Event::HolderExited { identity });
                    }
                }
                Ok(Err(_died)) => tracing::error!("the holder-pid beat's reading task died"),
                Err(_overrun) => {
                    tracing::debug!("the holder-pid beat overran its bound; the next one reads again");
                }
            }
        });
    }

    /// Keep the holder-pid beat armed while any hold carries a pid (rules R2.3,
    /// R2.7), and disarmed where none does: the beat is the actor's own deadline
    /// beside the core's, armed at [`HOLDER_BEAT`] - the Python's `HOLD_BEAT_S`.
    fn refresh_holder_beat(&mut self, now: Instant) {
        let watching = self.core.holds.values().any(|hold| hold.pid.is_some());
        if !watching {
            self.holder_beat_at = None;
            return;
        }
        if self.holder_beat_at.is_none() {
            self.holder_beat_at = Some(now + HOLDER_BEAT);
        }
    }

    /// Start the op's engine operation in its own task, bounded by the op's
    /// deadline read from the core's op table (design.md §3.1: "The actor
    /// runs each effect in its own task, with the op's deadline", §3.3: an
    /// overrun "is reported as `OpDone {op, Err(TimedOut)}` by the actor's
    /// deadline timer; the task is aborted"). A `Load` also arms the
    /// `exited()` watcher that reports `Event::ProcessExited`.
    fn spawn_op(&mut self, op: OpId, replica: ReplicaId, kind: OpKind, now: Instant) {
        if kind == OpKind::Load {
            self.log_restart_if_died(replica);
        }
        // SWAPLOG r1: one line for every engine op the router runs. The start
        // is written here, before anything can fail - the no-backend report
        // below comes back as this op's `Event::OpDone` through the same
        // channel the loop reaps, and the end line is written from the record
        // this leaves for it. The core stays pure: the line and the record
        // are the actor's own.
        let model = self
            .core
            .replicas
            .get(&replica)
            .map_or(ModelId::default(), |entry| entry.model);
        let name = swap_model_name(&self.core, replica);
        let cards = swap_cards(&self.core, replica);
        let target = swap_target(&self.core, model);
        tracing::info!(
            target: "flowtilla::swap",
            event = "start",
            op = op.0,
            kind = swap_kind_word(kind),
            model = %name,
            replica = replica.0,
            cards = %cards,
            for_model = %target,
            "swap start: {} {name} replica {} cards [{cards}] for {target}",
            swap_kind_word(kind),
            replica.0,
        );
        let generation = self
            .core
            .replicas
            .get(&replica)
            .and_then(|entry| replica_generation(&entry.state))
            .unwrap_or_default();
        self.swap_log.insert(
            op,
            SwapLogEntry {
                kind,
                model: name,
                replica,
                generation,
                cards,
                target,
                started: now,
            },
        );
        let Some(backend) = self.backends.get(&replica).cloned() else {
            tracing::error!("replica {replica:?} has no backend; op {op:?} fails");
            let _ = self.report_tx.send(Event::OpDone {
                op,
                result: Err(Outcome::EngineStuck {
                    message: format!("no backend was wired for replica {replica:?}"),
                }),
            });
            return;
        };
        // The op's deadline from the core; where the core armed no table
        // entry (a replica whose state could not carry the op), the actor's
        // own op bound keeps the wait bounded all the same.
        let deadline = self
            .core
            .ops
            .get(&op)
            .map_or(now + OP_DEADLINE, |record| record.deadline);
        if matches!(kind, OpKind::Unload | OpKind::Evict) {
            self.asked_end.insert((replica, generation));
        }
        let what = format!("op {op:?} on replica {replica:?} ({kind:?})");
        let run = build_op(OpEnv {
            backend: Arc::clone(&backend),
            kind,
            spec: self.launch_spec(replica),
            generation: EngineGeneration(generation.0),
            room: self.ram_room(),
            report_tx: self.report_tx.clone(),
            replica,
            pid_slot: Arc::new(AtomicU32::new(0)),
            hardware: self.hardware.clone(),
        });
        let task = self.op_tasks.spawn(async move {
            // `CatchPanic` is design.md §3.3's catch: the panic is polled away
            // here, where the op it belongs to is still known, so the core's op
            // state machine takes its failure transition instead of losing the
            // completion. `timeout` is §3.3's deadline: past it the future is
            // dropped, which stops the effect where it stands.
            let outcome = timeout(deadline.saturating_duration_since(now), CatchPanic::new(run)).await;
            let result = match outcome {
                Ok(Ok(result)) => result,
                // design.md §3.3: a panicking effect task is reported, not lost.
                Ok(Err(())) => Err(Outcome::EngineStuck {
                    message: format!("the effect task for {what} panicked"),
                }),
                // The bound ran out: the future is dropped here, which is
                // what stops the task, and the failure is reported.
                Err(_elapsed) => Err(op_overrun(&what)),
            };
            // The actor's own reap carries it: an effect's word reaches the
            // core through the loop that owns the core, so a task that ends
            // without an answer is seen where the answer would have been.
            Event::OpDone { op, result }
        });
        // SWAPLOG r4: the task's own id, so a `JoinError` that names this task
        // can be traced back to the op and its `swap_log` record ended when the
        // task dies without reporting. The op's `OpDone` drops it again.
        self.swap_task.insert(task.id(), op);
        if kind == OpKind::Load {
            // The worker's wait on the child (design.md §3.1): the process
            // going is `Event::ProcessExited`, generation echoed as the
            // start's.
            let wtx = self.report_tx.clone();
            self.side_tasks.spawn(async move {
                let exit = backend.exited_task().await;
                let _ = wtx.send(Event::ProcessExited {
                    pid: exit.pid,
                    generation: Generation(exit.generation.0),
                });
            });
        }
    }

    /// The launch spec the core's books allow: the full spec the start-up
    /// wiring stored for the replica's model (task 12c, `Setup::launch_spec`),
    /// the replica's own cards applied where it names none (`PL1b`), or -
    /// where the wiring stored none - the model's name and its replica's
    /// cards, as before the wiring.
    ///
    /// `PL1a` (R1.8): a placement carries its own spec - the variant's words
    /// and cards the start-up wiring booked per placement
    /// (`Setup::placement_launch_spec`) - and the placement's spec is read
    /// FIRST, then the model-wide one. The replica's placement is the one its
    /// state carries (the load's, the resident's), or - where the state
    /// carries none, a fresh load's `Loading` off a `Cold` replica - the one
    /// the model's books place it on (`Model::active`, which
    /// `placements::place` and `use_placement` moved). The replica's own cards
    /// ride on top where the stored spec names none (`PL1b`: a placement's
    /// spec carries the engine's cards alone, the replica's books carrying the
    /// encoder card folded in), so a fresh load launches on the placement's
    /// engine cards.
    fn launch_spec(&self, replica: ReplicaId) -> LaunchSpec {
        let entry = self.core.replicas.get(&replica);
        let name = entry
            .and_then(|replica| self.core.models.get(&replica.model))
            .map_or_else(String::new, |model| model.name.clone());
        let cards = entry
            .and_then(|replica| replica.cards.clone())
            .map_or_else(Vec::new, |cards| cards.into_iter().collect());
        let placement = entry
            .and_then(|one| carried_placement(&one.state))
            .or_else(|| entry.and_then(|one| self.core.models.get(&one.model)?.active));
        let stored = placement
            .and_then(|placement| entry.map(|one| (one.model, placement)))
            .and_then(|(model, placement)| self.launch_specs.get(&(model, Some(placement))))
            .or_else(|| entry.and_then(|one| self.launch_specs.get(&(one.model, None))));
        let stored = stored.cloned().unwrap_or_else(|| LaunchSpec::new(name.clone(), name));
        // `PL1b`: the stored spec's cards stand where it names some - a
        // placement's spec carries the ENGINE's cards, while the replica's
        // books carry the placement's cards with the encoder card folded in
        // (the fold serves conflicts and watching, `_placement_cards`,
        // `serve/router.py:87-97 @ basalt 0db0a4faa`, and `use_placement`
        // moves it onto the replica). The replica's cards ride on top only
        // where the stored spec names none (a plain model, or a spec built
        // without cards), as before.
        if stored.cards.is_empty() {
            stored.with_cards(cards)
        } else {
            stored
        }
    }

    /// The machine figures the mid-park RAM check answers with: the last
    /// snapshot's available RAM and the configured floor (rules R3.2, R4.6).
    ///
    /// NOTE(task 12 report): the Python asks `ram_check()` again after the
    /// cache came down, mid-park; the core has no event that carries a fresh
    /// measurement in and a verdict out, so the actor answers with the
    /// op-start reading. An `Event`/`Effect` pair for the mid-park check is
    /// the missing core vocabulary.
    fn ram_room(&self) -> (Option<u64>, u64) {
        let available = self
            .core
            .snapshot
            .as_ref()
            .and_then(|(snapshot, _)| snapshot.available_ram_mib);
        (available, self.core.config.ram_floor_mib)
    }

    /// `Effect::PersistRamNeeds`: the ledger write on a blocking task,
    /// bounded; its failure comes back as `Event::PersistFailed`, which the
    /// core only logs (rule R4.4).
    fn spawn_persist(&mut self) {
        let needs = self.core.ram_needs.clone();
        let hook = Arc::clone(&self.hooks.persist);
        let tx = self.report_tx.clone();
        self.side_tasks.spawn(async move {
            let write = timeout(PERSIST_WAIT, tokio::task::spawn_blocking(move || hook.persist(&needs))).await;
            match write {
                Ok(Ok(Ok(()))) => {}
                Ok(Ok(Err(reason))) => {
                    let _ = tx.send(Event::PersistFailed { reason });
                }
                Ok(Err(_died)) => tracing::error!("the RAM-needs persist task died"),
                Err(_overrun) => {
                    tracing::error!("the RAM-needs persist overran its bound; the books carry on (rule R4.4)");
                }
            }
        });
    }

    /// `Effect::ReadRam`: read the machine once on a bounded blocking task
    /// and report it as `Event::Hw` (design.md §3.4: "NVML never runs inside
    /// the core or on a handler"; a reader that cannot produce a reading
    /// contributes as if it were not there, never an error, as
    /// `MachineReader::snapshot` does).
    fn spawn_machine_read(&mut self, now: Instant) {
        let hardware = self.hardware.clone();
        let tx = self.report_tx.clone();
        let read = move || match hardware.as_ref() {
            Some(hw) => Snapshot {
                taken_at: now,
                cards: hw.cards().unwrap_or_else(|why| {
                    tracing::warn!("the card reading failed: {why}");
                    Vec::new()
                }),
                available_ram_mib: hw.available_ram_mib().ok(),
            },
            None => Snapshot {
                taken_at: now,
                cards: Vec::new(),
                available_ram_mib: None,
            },
        };
        self.side_tasks.spawn(async move {
            match timeout(MACHINE_READ_WAIT, tokio::task::spawn_blocking(read)).await {
                Ok(Ok(snapshot)) => {
                    let _ = tx.send(Event::Hw(snapshot));
                }
                Ok(Err(_died)) => tracing::error!("the machine-reading task died"),
                Err(_overrun) => {
                    tracing::error!("the machine reading overran its bound; the core keeps its last snapshot");
                }
            }
        });
    }

    /// End, in the shutdown order the rules give (rule F11, the Python's
    /// `stop`, `serve/router.py` L756-786, made bounded, `docs/design.md`
    /// §3.1: "every wait has a deadline"):
    ///
    /// 1. no new work is taken (F11's `stopping = True`, armed with the `Stop`
    ///    event itself),
    /// 2. the effect tasks that are already running end, bounded - in the
    ///    Python's words the wait for the sleep-control op, in ours the wait
    ///    for every op task - and what they answer still reaches the core,
    /// 3. every waiter left is answered: nobody hangs on a shutdown that will
    ///    never answer (`docs/design.md` §3.3),
    /// 4. the engines end in the Python's order, each with a bounded wait of
    ///    its own: the loaded model first, then the parked ones - "the loaded
    ///    model ends first: a parked one gets its VRAM back to exit",
    ///    `serve/router.py` L776 - and last the processes no engine call can
    ///    end anymore, which only the actor kills (design.md §4.1),
    /// 5. the side tasks (which only report) are aborted, not waited for,
    /// 6. the actor ends and hands the `Core` to `stop()`.
    async fn finish(mut self) {
        self.cmd_rx.close();
        self.cmd_open = false;
        self.drain_effect_tasks().await;
        self.router.close_all();
        // The registration waits are answered too: nobody hangs on a server
        // that ended (design.md §3.3, "every waiter answered"). Their channels
        // close here, which the HTTP layer answers as the 503 every gone
        // router's command gets.
        self.reg_waiting.clear();
        self.stop_engines().await;
        self.side_tasks.abort_all();
        while let Some(done) = self.side_tasks.join_next().await {
            if let Err(err) = done {
                if !err.is_cancelled() {
                    tracing::error!("a side task died during the shutdown: {err}");
                }
            }
        }
        let Self { core, stopped_tx, .. } = self;
        let _ = stopped_tx.send(Some(Arc::new(core)));
    }

    /// Step 2 of [`Actor::finish`]: wait out the effect tasks the drain has
    /// left, bounded by the drain bound armed with the `Stop` event, then abort
    /// what the bound did not wait out (design.md §3.3: shutdown "waits
    /// (bounded) for op tasks"). The cap is the largest bound any in-flight
    /// task needs: [`end_wait`]`(true)`, the disk-tier ladder, when an
    /// in-flight op is an `Unload` or an `Evict` on a replica whose launch
    /// has a disk tier (its `QUIT` write is not cut short), else the drain
    /// bound armed with the `Stop` event. A completion that arrives while
    /// this waits still goes through the core, so the books an ending op
    /// owns move before the shutdown closes them.
    async fn drain_effect_tasks(&mut self) {
        let mut bound = self.drain_at.map_or(OP_DRAIN_WAIT, |at| self.clock.until(at));
        if self.core.ops.values().any(|op| {
            matches!(op.kind, OpKind::Unload | OpKind::Evict)
                && launch_has_disk_tier(&self.launch_spec(op.target).engine_words)
        }) {
            bound = bound.max(end_wait(true));
        }
        let mut stop_extra = Duration::ZERO;
        let mut has_stop = false;
        for op in self.core.ops.values() {
            if !matches!(op.kind, OpKind::Unload | OpKind::Evict) {
                continue;
            }
            has_stop = true;
            if let Some(backend) = self.backends.get(&op.target) {
                stop_extra = stop_extra.max(backend.stop_extra());
            }
        }
        if has_stop {
            bound = bound.max(OP_DRAIN_WAIT.saturating_add(stop_extra));
        }
        let drained = timeout(bound, async {
            while let Some(done) = self.op_tasks.join_next().await {
                match done {
                    Ok(event) => self.on_event(event, None, None),
                    Err(err) if err.is_cancelled() => {
                        // SWAPLOG r4: the aborted task's op gets its end line
                        // (`aborted: ...`), keyed on the task's own death.
                        self.end_lost_task(&err, self.clock.now());
                    }
                    Err(err) => {
                        // SWAPLOG r4: the dead task's op gets its end line
                        // (`lost: ...`), keyed on the task's own death.
                        self.end_lost_task(&err, self.clock.now());
                        tracing::error!("an effect task died during the stop drain: {err}");
                    }
                }
            }
        })
        .await;
        if drained.is_err() {
            tracing::warn!(
                "the stop drain ran out its bound: the effect tasks it still holds are aborted \
                 (design.md §3.3; their ops are left to the core's own deadline sweep)"
            );
        }
        self.op_tasks.abort_all();
        while let Some(done) = self.op_tasks.join_next().await {
            match done {
                // SWAPLOG r5: a task that had already finished with its op's
                // report when the bound ran out is joined as `Ok` here. The
                // abort left it standing, but the core is not driven after the
                // bound ran out (as today), so only its end line is written -
                // a start the op opened must not be left without an end.
                Ok(Event::OpDone { op, result }) => self.end_reported_op(op, &result, self.clock.now()),
                // Any other completion is ignored, as before.
                Ok(_) => {}
                // SWAPLOG r4: every task the abort left that died is an op that
                // never reported - its end line (`aborted: ...` for the
                // shutdown's abort, `lost: ...` for one that died on its own)
                // is keyed on the task's own death here.
                Err(err) => {
                    self.end_lost_task(&err, self.clock.now());
                    if !err.is_cancelled() {
                        tracing::error!("an op task died during the stop drain: {err}");
                    }
                }
            }
        }
    }

    /// Step 4 of [`Actor::finish`]: the engines, in the Python's order.
    ///
    /// F11 (`serve/router.py::Router.stop`) marks every engine stopping, waits
    /// for the sleep-control op, and then `serve/server.py::main`'s stop path
    /// calls each engine's `close()` (`serve/engine/process.py::ProcessEngine.close`),
    /// loaded first, then the parked ones, because a parked model gets its
    /// VRAM back only once the loaded one has left. `close()` resumes a
    /// sleeping engine and then sends `QUIT` and waits its ladder - the
    /// backend's `unload` - so `Parked` and `Asleep` with `external: false`
    /// are closed through `unload_op`, not `evict_op` (a bare kill of a
    /// sleeping engine). Only `Asleep` with `external: true` keeps
    /// `evict_op`: Python's `discard` for an engine an external owner put to
    /// sleep. Within each group the order is [`crate::park::evict::stop_order`]'s,
    /// not the replica map's. A state that names a process no engine call can
    /// end anymore (a load the drain left unfinished, an engine that survived
    /// its ladder, one already ending) leaves by the hard kill, and only the
    /// actor kills (design.md §4.1, §4.5).
    async fn stop_engines(&mut self) {
        let mut loaded = Vec::new();
        let mut parked = Vec::new();
        let mut mid_op = Vec::new();
        for (replica, entry) in &self.core.replicas {
            match &entry.state {
                ReplicaState::Resident { .. } => loaded.push(*replica),
                ReplicaState::Parked { .. } | ReplicaState::Asleep { .. } => parked.push(*replica),
                // The drain aborted its engine call halfway: no call of the
                // shutdown's own owns that engine, and the state names no
                // process to end, so its tree is what the kill below reads.
                ReplicaState::Loading { .. }
                | ReplicaState::Waking { .. }
                | ReplicaState::Parking { .. }
                | ReplicaState::Sleeping { .. }
                | ReplicaState::Unloading { .. } => mid_op.push(*replica),
                // Nothing running, or an ending its own order and its own
                // deadline are already driving: the shutdown starts no second
                // one.
                ReplicaState::Cold
                | ReplicaState::Exiting { .. }
                | ReplicaState::Killing { .. }
                | ReplicaState::Stuck { .. } => {}
            }
        }
        // Within each group, `stop_order`'s order rather than map order;
        // replicas `stop_order` does not name keep their map order, after
        // the named ones (the stable sort below preserves it).
        let order = crate::park::evict::stop_order(&self.core);
        let rank = |replica: &ReplicaId| order.iter().position(|named| named == replica).unwrap_or(usize::MAX);
        loaded.sort_by_key(|replica| rank(replica));
        parked.sort_by_key(|replica| rank(replica));
        let mut left = self.end_engines("loaded", &loaded, ReplicaBackend::unload_op).await;
        for replica in parked {
            let end = match self.core.replicas.get(&replica).map(|entry| &entry.state) {
                Some(ReplicaState::Asleep { external: true, .. }) => ReplicaBackend::evict_op,
                // `Parked` and `Asleep` with `external: false`: `close()`
                // resumes a sleeping engine, then `QUIT` - `unload_op`.
                _ => ReplicaBackend::unload_op,
            };
            if let Some(left_one) = self.end_one("parked", replica, end).await {
                left.push(left_one);
            }
        }
        left.extend(mid_op);
        for replica in left {
            for pid in self.core.pids.get(&replica).cloned().unwrap_or_default() {
                self.asked_pids.insert(pid);
                tracing::info!(
                    "ending process {pid} on the shutdown's word: \
                     no engine call owns its end and no kill order was given for it"
                );
                self.hooks.kill.kill(pid);
            }
        }
    }

    /// One shutdown group of engines, ended one after the other and each
    /// bounded by that engine's own shutdown ladder: `QUIT_S` + `TERM_S` +
    /// `KILL_S` in `flowtilla_engine::bounds` ([`crate::bounds::OP_DRAIN_WAIT`]),
    /// or `QUIT_DISK_S` + `TERM_S` + `KILL_S` when the replica's launch
    /// (its [`Actor::launch_spec`]) has a disk conversation tier - the
    /// `quit_s` pick of `serve/engine/process.py::ProcessEngine.close` -
    /// so a disk-tier engine's `QUIT` write is not cut short. An engine
    /// that overruns its own ladder is not waited past, and the shutdown
    /// carries on without it - F11 closes every engine, and one that cannot
    /// end is the operator's story, not a hang.
    ///
    /// The replicas whose engine did *not* end well come back, so
    /// [`Actor::stop_engines`] can end their processes by the hard kill.
    async fn end_engines(
        &mut self,
        what: &str,
        replicas: &[ReplicaId],
        end: fn(Arc<dyn ReplicaBackend>) -> BoxedFuture<EngineResult<()>>,
    ) -> Vec<ReplicaId> {
        let mut left = Vec::new();
        for replica in replicas {
            if let Some(left_one) = self.end_one(what, *replica, end).await {
                left.push(left_one);
            }
        }
        left
    }

    /// End one engine of a shutdown group, bounded as [`Actor::end_engines`]
    /// bounds it; `Some(replica)` when the engine did not end and is left
    /// for [`Actor::stop_engines`]' hard kill.
    async fn end_one(
        &mut self,
        what: &str,
        replica: ReplicaId,
        end: fn(Arc<dyn ReplicaBackend>) -> BoxedFuture<EngineResult<()>>,
    ) -> Option<ReplicaId> {
        let Some(backend) = self.backends.get(&replica).cloned() else {
            // No backend can close this engine, so it is left for
            // `stop_engines` to kill by pid - skipping it here would
            // leave the process outliving the router.
            return Some(replica);
        };
        let bound = end_wait(launch_has_disk_tier(&self.launch_spec(replica).engine_words))
            .saturating_add(backend.stop_extra());
        match timeout(bound, end(backend)).await {
            Ok(Ok(())) => {
                tracing::info!("the {what} engine of {replica:?} ended on the shutdown's word");
                None
            }
            Ok(Err(error)) => {
                tracing::warn!("ending the {what} engine of {replica:?} did not end well: {error}");
                Some(replica)
            }
            Err(_elapsed) => {
                tracing::warn!("ending the {what} engine of {replica:?} overran its bound; it is left");
                Some(replica)
            }
        }
    }
}

/// Whether a launch's engine words have a disk conversation tier: the
/// `quit_s` pick of `serve/engine/process.py::ProcessEngine.close`, as
/// `flowtilla_engine`'s `Bounds::production` reads it - the word after the
/// last `--conversation-cache-disk-mib` is present, non-empty and not
/// `"0"` (a string comparison, so `"000"` counts).
fn launch_has_disk_tier(words: &[String]) -> bool {
    words
        .iter()
        .rposition(|word| word == "--conversation-cache-disk-mib")
        .and_then(|at| words.get(at + 1))
        .filter(|value| !value.is_empty())
        .is_some_and(|value| value != "0")
}

/// Everything one op future needs, moved into it.
struct OpEnv {
    backend: Arc<dyn ReplicaBackend>,
    kind: OpKind,
    spec: LaunchSpec,
    generation: EngineGeneration,
    room: (Option<u64>, u64),
    report_tx: mpsc::UnboundedSender<Event>,
    replica: ReplicaId,
    /// The spawned main pid, for the load's RAM measure (rule R4.3).
    pid_slot: Arc<AtomicU32>,
    hardware: Option<Arc<dyn Hardware>>,
}

/// A failed `Load` carries the backend's death note when it died: Python's
/// `EngineStartError` / `EngineDied` text ends with
/// `serve/engine/process.py::ProcessEngine.death_note`, so the note is
/// appended as `{message}: {note}` where the outcome does not already carry
/// it, and the outcome's kind is kept so the API maps it as before. A
/// backend with no note - a timeout, a refusal, an engine still alive -
/// leaves the outcome as it is.
fn with_death_note(result: Result<OpResult, Outcome>, backend: &Arc<dyn ReplicaBackend>) -> Result<OpResult, Outcome> {
    let Err(mut outcome) = result else {
        return result;
    };
    let Some(note) = backend.backend_death_note() else {
        return Err(outcome);
    };
    if outcome.to_string().contains(&note) {
        return Err(outcome);
    }
    let unwrapped = outcome.to_string();
    match &mut outcome {
        Outcome::GpuBusy { message, .. }
        | Outcome::ModelUnavailable { message }
        | Outcome::ModelBusy { message }
        | Outcome::EngineDied { message }
        | Outcome::EngineStuck { message } => {
            *message = format!("{message}: {note}");
        }
        Outcome::RamShort { wrapped, .. } => {
            *wrapped = Some(match wrapped.take() {
                Some(text) => format!("{text}: {note}"),
                None => format!("{unwrapped}: {note}"),
            });
        }
    }
    Err(outcome)
}

/// Build one op's future: the backend call, its success already mapped to the
/// core's `OpResult` for its kind, its error mapped by
/// [`map_engine_error`], and its output `Result` flattened to one value the
/// task can report.
fn build_op(env: OpEnv) -> BoxedFuture<Result<OpResult, Outcome>> {
    match env.kind {
        OpKind::Load => {
            let OpEnv {
                backend,
                spec,
                generation,
                report_tx,
                replica,
                pid_slot,
                hardware,
                ..
            } = env;
            let slot = Arc::clone(&pid_slot);
            let on_spawn: SpawnReport = Box::new(move |spawned: Spawned| {
                if let Some(main) = spawned.pids.first() {
                    slot.store(*main, Ordering::Relaxed);
                }
                // The pid tree joins the core as soon as the process exists
                // (design.md §3.1, rule R1.2).
                let _ = report_tx.send(Event::Spawned {
                    replica,
                    generation: Generation(spawned.generation.0),
                    pids: spawned.pids,
                });
            });
            Box::pin(async move {
                let death_backend = Arc::clone(&backend);
                match backend.start_op(spec, generation, on_spawn).await {
                    // R4.3: a weights load that ended measures its RAM; `None`
                    // where no machine seam can read it.
                    Ok(_ready) => Ok(OpResult::Loaded {
                        measured_mib: measure_loaded(hardware.as_ref(), &pid_slot),
                    }),
                    Err(error) => with_death_note(map_engine_error(error), &death_backend),
                }
            })
        }
        OpKind::Unload => {
            let OpEnv { backend, .. } = env;
            Box::pin(async move { end_with(backend.unload_op().await) })
        }
        OpKind::Park => {
            let OpEnv { backend, room, .. } = env;
            let fits = park_check(room);
            Box::pin(async move { end_with_park(backend.park_op(fits).await) })
        }
        OpKind::Evict => {
            let OpEnv { backend, .. } = env;
            Box::pin(async move { end_with(backend.evict_op().await) })
        }
        OpKind::Sleep => {
            let OpEnv { backend, room, .. } = env;
            let fits = park_check(room);
            Box::pin(async move { end_with_park(backend.sleep_op(fits).await) })
        }
        OpKind::WakeFromSleep => {
            let OpEnv { backend, .. } = env;
            Box::pin(async move { end_with(backend.wake_from_sleep_op().await) })
        }
    }
}

/// The mid-park RAM answer, from the op-start reading (see
/// [`Actor::ram_room`] for why it is the op-start reading): a state that
/// would drive the available RAM under the floor is refused; an unreadable
/// machine or an unmeasurable state is never refused on a guess (M2: a
/// reading that cannot be read says nothing).
fn park_check(room: (Option<u64>, u64)) -> ParkCheck {
    let (available, floor) = room;
    Box::new(
        move |parked: flowtilla_engine::backend::Parked| match (parked.ram_mib, available) {
            (Some(held), Some(avail)) => avail.saturating_sub(held) >= floor,
            _ => true,
        },
    )
}

/// A plain `Ok(())` answer is the core's `OpResult::Done`.
fn end_with(result: flowtilla_engine::outcome::EngineResult<()>) -> Result<OpResult, Outcome> {
    match result {
        Ok(()) => Ok(OpResult::Done),
        Err(error) => map_engine_error(error),
    }
}

/// A park or sleep answer, measured.
fn end_with_park(
    result: flowtilla_engine::outcome::EngineResult<flowtilla_engine::backend::ParkOutcome>,
) -> Result<OpResult, Outcome> {
    match result {
        Ok(outcome) => Ok(map_park_outcome(outcome)),
        Err(error) => map_engine_error(error),
    }
}

/// The load's measured RAM (rule R4.3's `_measure`): the engine process's own
/// anonymous RAM through the machine seam, or `None` where there is no seam
/// or no reading to be had.
fn measure_loaded(hardware: Option<&Arc<dyn Hardware>>, pid_slot: &AtomicU32) -> Option<u64> {
    let hardware = hardware?;
    let pid = pid_slot.load(Ordering::Relaxed);
    if pid == 0 {
        return None;
    }
    hardware.pid_memory_mib(pid).ok().flatten()
}

/// The waiting command channels and the keys their replies are routed by.
///
/// The design's one channel of commands means the actor is the reply router
/// (design.md §3.1): every reply that names a turn goes by that turn through
/// `by_turn` — `Granted`, `Failed`, `Turn`, and a `Reply::Reserved`, which
/// names the reserve command's own turn (R2.5). Routing a reserve's awaited
/// answers by the hold it names could not work: the hold a parked repeat names
/// is a hold other reserves wait on too (a repeat books none), and the dead
/// pid's refusal names no hold at all — keying a hold to the first reserve
/// that named it delivered one client's answer to another client's waiter and
/// dropped the rest. A `Reserved` whose turn has no waiter is dropped and
/// logged, never handed to another command. The variants that carry no id at
/// all belong to the command the core is answering right now — every such
/// emission site in the core answers the event that produced it synchronously.
#[derive(Default)]
pub(crate) struct ReplyRouter {
    by_turn: BTreeMap<TurnId, oneshot::Sender<Reply>>,
    current: Option<oneshot::Sender<Reply>>,
    current_turn: Option<TurnId>,
}

impl ReplyRouter {
    /// The event about to be handled, and the command waiting on it.
    fn begin(&mut self, tx: Option<oneshot::Sender<Reply>>, owner: ReplyOwner) {
        self.current = tx;
        self.current_turn = owner.turn();
    }

    fn take_turn(&mut self, turn: TurnId) -> Option<oneshot::Sender<Reply>> {
        self.by_turn.remove(&turn).or_else(|| {
            if self.current_turn == Some(turn) {
                self.current.take()
            } else {
                None
            }
        })
    }

    /// Route one `Reply` effect; `Some(turn)` when a grant's receiver was
    /// gone and its turn must be treated as left (design.md §3.2).
    fn route(&mut self, reply: &Reply) -> Option<TurnId> {
        let tx = match reply {
            Reply::Granted { turn, .. }
            | Reply::Failed { turn, .. }
            | Reply::Turn { turn }
            // A reserve's answer - the synchronous one emitted while its own
            // command is handled (`take_turn`'s `current_turn` arm) as well as
            // the awaited ones that come on later events (the drain's
            // completion, the window's `Tick`, a liveness reading, a release) -
            // names the reserve command's turn and reaches exactly that
            // command's waiter. A `Reserved` whose turn has no waiter (gone,
            // or never parked) is dropped and logged below, never handed to
            // the command being handled: that is another command's sender
            // (the review's item c).
            | Reply::Reserved { turn, .. } => self.take_turn(*turn),
            // These variants carry no request id (reported, task 12a): each
            // is emitted while the command it answers is handled, so it
            // belongs to the current command.
            Reply::Released { .. }
            | Reply::Error { .. }
            | Reply::Preloaded { .. }
            | Reply::Unloaded { .. }
            | Reply::Slept { .. }
            | Reply::Vram { .. }
            | Reply::Cards(_)
            | Reply::Slots(_)
            | Reply::Metrics(_)
            | Reply::History(_)
            | Reply::Telemetry(_)
            | Reply::Stopped => self.current.take(),
        };
        let Some(tx) = tx else {
            tracing::debug!("reply {reply} has no waiting command; dropped");
            return None;
        };
        if tx.send(reply.clone()).is_err() {
            if let Reply::Granted { turn, .. } = reply {
                // design.md §3.2: the grant cannot be delivered; that turn
                // left. The actor answers it with its own Leave.
                return Some(*turn);
            }
        }
        None
    }

    /// The event finished: keep a still-waiting turn-keyed command for its
    /// later grant or failure; drop the rest (the handler sees a closed
    /// channel, which is an answer, not a hang).
    fn end_event(&mut self, core: &Core, owner: ReplyOwner) {
        self.current_turn = None;
        let Some(tx) = self.current.take() else {
            return;
        };
        match owner {
            ReplyOwner::TurnBased(turn) => {
                if core.turns.contains_key(&turn) {
                    self.by_turn.insert(turn, tx);
                } else {
                    // The core took no turn for it (a tombstone it consumed,
                    // an unknown model): the id is spent and the channel
                    // closes. Task 12c's `REGISTER_WAIT_S` hold covers the
                    // unknown model upstream.
                    tracing::debug!("the core took no turn for {turn:?}; its handler's channel closes");
                }
            }
            ReplyOwner::Reserve(turn) => {
                // A reserve that is still waiting (parked on a reading, on
                // its holds or on the answer window - rule R2.5) waits here
                // for its answer the way a join waits for its grant: the
                // awaited answers come on later events and each carries this
                // command's turn in `Reply::Reserved`.
                self.by_turn.insert(turn, tx);
            }
            ReplyOwner::None => {}
        }
    }

    /// Nobody will answer these anymore: close them all (the stop path and
    /// the actor's end).
    fn close_all(&mut self) {
        self.current = None;
        self.current_turn = None;
        self.by_turn.clear();
    }
}

/// Print a swap note (W3) as an `event = "note"` line on the swap target, the
/// line the events file keeps and the Timeline draws as one row.
fn log_swap_note(note: &SwapNote) {
    tracing::info!(
        target: "flowtilla::swap",
        event = "note",
        kind = note.kind,
        model = %note.model,
        cards = %note.cards,
        for_model = %note.for_model,
        "{}",
        note.message,
    );
}

#[cfg(test)]
mod swap_note_line {
    use serde_json::Value;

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

    fn capture() -> (tracing::subscriber::DefaultGuard, std::sync::mpsc::Receiver<Vec<u8>>) {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(4096);
        let subscriber = tracing_subscriber::fmt()
            .json()
            .with_ansi(false)
            .with_writer(Capture(tx))
            .finish();
        let guard = tracing::subscriber::set_default(subscriber);
        (guard, rx)
    }

    fn captured_text(rx: &std::sync::mpsc::Receiver<Vec<u8>>) -> String {
        let mut text = String::new();
        while let Ok(buf) = rx.try_recv() {
            text.push_str(&String::from_utf8_lossy(&buf));
        }
        text
    }

    fn swap_events(text: &str) -> Vec<Value> {
        text.lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .filter(|event| event.get("target").and_then(|target| target.as_str()) == Some("flowtilla::swap"))
            .collect()
    }

    #[test]
    fn a_swap_note_prints_one_note_event_on_the_swap_target() {
        let (_guard, rx) = capture();
        super::log_swap_note(&crate::core::types::SwapNote {
            kind: "grow_evict",
            model: "Q".into(),
            cards: "0".into(),
            for_model: "D".into(),
            message: "D: grow-evict: unloading idle Q".into(),
        });

        let events = swap_events(&captured_text(&rx));
        assert_eq!(events.len(), 1, "captured swap events: {events:?}");
        let [event] = events.as_slice() else {
            panic!("expected exactly one swap event");
        };
        let Some(fields) = event.get("fields") else {
            panic!("the note event has no fields");
        };
        assert_eq!(fields.get("event").and_then(Value::as_str), Some("note"));
        assert_eq!(fields.get("kind").and_then(Value::as_str), Some("grow_evict"));
        assert_eq!(fields.get("model").and_then(Value::as_str), Some("Q"));
        assert_eq!(fields.get("cards").and_then(Value::as_str), Some("0"));
        assert_eq!(fields.get("for_model").and_then(Value::as_str), Some("D"));
        assert_eq!(
            fields.get("message").and_then(Value::as_str),
            Some("D: grow-evict: unloading idle Q")
        );
    }
}
