//! The actor's view of the engines and of the two side effects that need a
//! machine seam: killing and persisting (`docs/plan.md` §6, task 12a;
//! `docs/design.md` §3.1, §3.3).
//!
//! `flowtilla_engine::backend::Backend` dispatches with `impl Future` and is
//! therefore not object-safe, so the actor reaches a replica through the
//! object-safe [`ReplicaBackend`] here: a blanket implementation boxes each
//! backend future at the one place its concrete type is known. The server's
//! backend enum (engine plan §"engine profiles") gets it for free.

use std::future::Future;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use flowtilla_engine::backend::{
    Backend, CacheFigures, EngineView, Exit, Forwarded, Generation as EngineGeneration, Health, LaunchSpec, Metrics,
    ParkCheck, ParkOutcome, Ready, SaveTotals, SlotRow, SlotTable, SpawnReport, TraceDump,
};
use flowtilla_engine::generate::{GenRequest, GenStream, Lease as EngineLease};
use flowtilla_engine::outcome::{EngineError, EngineResult};

use crate::core::types::{Generation, OpResult, Outcome, RamNeeds};
use crate::records::RequestSummary;

/// A future the actor can hold over a `dyn` backend: the concrete backend's
/// `impl Future` boxed where its type is known (the blanket implementation
/// below), so the trait stays object-safe.
pub type BoxedFuture<T> = Pin<Box<dyn Future<Output = T> + Send + 'static>>;

/// One replica's engine as the actor sees it: every [`Backend`] operation the
/// effect runner starts, boxed so the actor can hold replicas in a map. Every
/// backend gets this for free through the blanket implementation; an
/// operation's bound is the op's deadline, applied by the actor around the
/// whole future (`docs/design.md` §3.1: the actor "runs each effect in its own
/// task, with the op's deadline").
pub trait ReplicaBackend: Send + Sync + 'static {
    /// [`Backend::start`]: on the spawn report the actor sends
    /// `Event::Spawned` (`docs/design.md` §3.1).
    fn start_op(
        self: Arc<Self>,
        spec: LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> BoxedFuture<EngineResult<Ready>>;

    /// [`Backend::unload`].
    fn unload_op(self: Arc<Self>) -> BoxedFuture<EngineResult<()>>;

    /// [`Backend::park`], with the actor's RAM-room answer as `fits`.
    fn park_op(self: Arc<Self>, fits: ParkCheck) -> BoxedFuture<EngineResult<ParkOutcome>>;

    /// [`Backend::evict`].
    fn evict_op(self: Arc<Self>) -> BoxedFuture<EngineResult<()>>;

    /// [`Backend::sleep`], with the actor's RAM-room answer as `fits`.
    fn sleep_op(self: Arc<Self>, fits: ParkCheck) -> BoxedFuture<EngineResult<ParkOutcome>>;

    /// [`Backend::wake_from_sleep`].
    fn wake_from_sleep_op(self: Arc<Self>) -> BoxedFuture<EngineResult<()>>;

    /// [`Backend::vram`]: the machine's VRAM reserve for this replica's engine
    /// (`Effect::ApplyVramReserve`, task A10). Boxed like every other backend
    /// future; the actor runs it once the engine is up and logs the answer.
    fn vram_op(self: Arc<Self>, reserve_mib: Option<u64>) -> BoxedFuture<EngineResult<()>>;

    /// [`Backend::exited`]: the actor sends its `Exit` as
    /// `Event::ProcessExited` (`docs/design.md` §3.1).
    fn exited_task(self: Arc<Self>) -> BoxedFuture<Exit>;

    /// [`Backend::generate`]: one request's generation on this replica, for the
    /// handler that was granted a turn on it (`docs/design.md` §3.2: "The
    /// handler submits the request to that replica's engine session with the
    /// lease"). Boxed like every other backend future, so a handler can hold a
    /// replica through the object-safe seam.
    fn generate_op(self: Arc<Self>, lease: EngineLease, request: GenRequest) -> BoxedFuture<EngineResult<GenStream>>;

    /// [`Backend::health`]: the engine's running health (P0a). Boxed like the
    /// rest; the actor's views read it while the engine runs.
    fn health_op(self: Arc<Self>) -> BoxedFuture<EngineResult<Health>>;

    /// [`Backend::slots`]: the engine's slot table (P0a).
    fn slots_op(self: Arc<Self>) -> BoxedFuture<EngineResult<Vec<SlotRow>>>;

    /// [`Backend::slot_table`]: the engine's slot table with its queue depth
    /// (TG1b-1).
    fn slot_table_op(self: Arc<Self>) -> BoxedFuture<EngineResult<SlotTable>>;

    /// [`Backend::metrics`]: the engine's counters (P0a).
    fn metrics_op(self: Arc<Self>) -> BoxedFuture<EngineResult<Metrics>>;

    /// [`Backend::engine_view`]: what the engine shows of itself for `/metrics`
    /// (TM10b-1, G1).
    fn engine_view_op(self: Arc<Self>) -> BoxedFuture<EngineResult<EngineView>>;

    /// [`Backend::live_facts`]: the engine's live facts as a watch (ENGINE-FACTS),
    /// `None` for an adapter that keeps none. Synchronous: no op, no deadline.
    fn live_facts(&self) -> Option<tokio::sync::watch::Receiver<flowtilla_engine::backend::LiveFacts>>;

    /// [`Backend::answer_now`]: the soft stop of one request (P0a).
    fn answer_now_op(self: Arc<Self>, lease: EngineLease) -> BoxedFuture<EngineResult<()>>;

    /// [`Backend::wrap_up`]: the thinking-budget wrap-up of one request (P0a).
    fn wrap_up_op(self: Arc<Self>, lease: EngineLease) -> BoxedFuture<EngineResult<()>>;

    /// [`Backend::forward`]: the child's status and body, unchanged (P6.10 slice 2a).
    fn forward_op(
        self: Arc<Self>,
        lease: EngineLease,
        path: String,
        content_type: String,
        body: Vec<u8>,
    ) -> BoxedFuture<EngineResult<Forwarded>>;

    /// [`Backend::trace`]: the engine's flight-recorder dump (P4.11).
    fn trace_op(self: Arc<Self>) -> BoxedFuture<EngineResult<TraceDump>>;

    fn clear_cache_op(self: Arc<Self>) -> BoxedFuture<EngineResult<CacheFigures>>;

    /// Whether the replica's engine can take the machine's VRAM reserve live
    /// ([`Backend::capabilities`]'s `can_vram`, the question `POST /v1/vram`
    /// asks before it commands - Python's `hasattr(engine, "vram")`).
    /// Synchronous, like the trait's own: no op, no deadline.
    fn can_vram(&self) -> bool;

    /// Forwards [`Backend::conversation_saves`].
    fn conversation_saves(&self) -> Option<SaveTotals>;

    /// Forwards [`Backend::stop_extra`].
    fn stop_extra(&self) -> Duration;

    /// [`Backend::death_note`]: why the replica's engine last ended on its
    /// own, if it ever died. Synchronous, like the trait's own: no op, no
    /// deadline. The actor reads it when a process exit arrives unasked and
    /// when a load restarts an engine that ended by itself. Named apart
    /// from [`Backend::death_note`] so a wrapper implementing both traits
    /// reads either one unambiguously.
    fn backend_death_note(&self) -> Option<String> {
        None
    }

    /// [`Backend::log_path`]: the replica's engine log's path, for the
    /// death lines that name it. Synchronous, like the trait's own: no op,
    /// no deadline. The death lines omit `, log {path}` while it is unknown.
    fn log_path(&self) -> Option<std::path::PathBuf> {
        None
    }
}

impl<B: Backend> ReplicaBackend for B {
    fn start_op(
        self: Arc<Self>,
        spec: LaunchSpec,
        generation: EngineGeneration,
        on_spawn: SpawnReport,
    ) -> BoxedFuture<EngineResult<Ready>> {
        Box::pin(async move { self.start(&spec, generation, on_spawn).await })
    }

    fn unload_op(self: Arc<Self>) -> BoxedFuture<EngineResult<()>> {
        Box::pin(async move { self.unload().await })
    }

    fn park_op(self: Arc<Self>, fits: ParkCheck) -> BoxedFuture<EngineResult<ParkOutcome>> {
        Box::pin(async move { self.park(fits).await })
    }

    fn evict_op(self: Arc<Self>) -> BoxedFuture<EngineResult<()>> {
        Box::pin(async move { self.evict().await })
    }

    fn sleep_op(self: Arc<Self>, fits: ParkCheck) -> BoxedFuture<EngineResult<ParkOutcome>> {
        Box::pin(async move { self.sleep(fits).await })
    }

    fn wake_from_sleep_op(self: Arc<Self>) -> BoxedFuture<EngineResult<()>> {
        Box::pin(async move { self.wake_from_sleep().await })
    }

    fn vram_op(self: Arc<Self>, reserve_mib: Option<u64>) -> BoxedFuture<EngineResult<()>> {
        Box::pin(async move { self.vram(reserve_mib).await })
    }

    fn exited_task(self: Arc<Self>) -> BoxedFuture<Exit> {
        Box::pin(async move { self.exited().await })
    }

    fn generate_op(self: Arc<Self>, lease: EngineLease, request: GenRequest) -> BoxedFuture<EngineResult<GenStream>> {
        Box::pin(async move { self.generate(lease, request).await })
    }

    fn health_op(self: Arc<Self>) -> BoxedFuture<EngineResult<Health>> {
        Box::pin(async move { self.health().await })
    }

    fn slots_op(self: Arc<Self>) -> BoxedFuture<EngineResult<Vec<SlotRow>>> {
        Box::pin(async move { self.slots().await })
    }

    fn slot_table_op(self: Arc<Self>) -> BoxedFuture<EngineResult<SlotTable>> {
        Box::pin(async move { self.slot_table().await })
    }

    fn metrics_op(self: Arc<Self>) -> BoxedFuture<EngineResult<Metrics>> {
        Box::pin(async move { self.metrics().await })
    }

    fn engine_view_op(self: Arc<Self>) -> BoxedFuture<EngineResult<EngineView>> {
        Box::pin(async move { self.engine_view().await })
    }

    fn live_facts(&self) -> Option<tokio::sync::watch::Receiver<flowtilla_engine::backend::LiveFacts>> {
        Backend::live_facts(self)
    }

    fn conversation_saves(&self) -> Option<SaveTotals> {
        Backend::conversation_saves(self)
    }

    fn stop_extra(&self) -> Duration {
        Backend::stop_extra(self)
    }

    fn answer_now_op(self: Arc<Self>, lease: EngineLease) -> BoxedFuture<EngineResult<()>> {
        Box::pin(async move { self.answer_now(lease).await })
    }

    fn wrap_up_op(self: Arc<Self>, lease: EngineLease) -> BoxedFuture<EngineResult<()>> {
        Box::pin(async move { self.wrap_up(lease).await })
    }

    fn forward_op(
        self: Arc<Self>,
        lease: EngineLease,
        path: String,
        content_type: String,
        body: Vec<u8>,
    ) -> BoxedFuture<EngineResult<Forwarded>> {
        Box::pin(async move { self.forward(lease, &path, &content_type, body).await })
    }

    fn trace_op(self: Arc<Self>) -> BoxedFuture<EngineResult<TraceDump>> {
        Box::pin(async move { self.trace().await })
    }

    fn clear_cache_op(self: Arc<Self>) -> BoxedFuture<EngineResult<CacheFigures>> {
        Box::pin(async move { self.clear_cache().await })
    }

    fn can_vram(&self) -> bool {
        Backend::capabilities(self).can_vram
    }

    fn backend_death_note(&self) -> Option<String> {
        Backend::death_note(self)
    }

    fn log_path(&self) -> Option<std::path::PathBuf> {
        Backend::log_path(self)
    }
}

/// What the actor does when the core asks it to end a process (`Effect::Kill`,
/// design.md §4.1: "only the actor kills"). The hook runs in the actor's loop
/// and must not block it: in production it sends a signal, in tests it records.
pub trait KillHook: Send + Sync + 'static {
    /// Ask process `pid` to end. Which signal, and what escalation follows,
    /// is the production hook's (its supervision ladder is task 12b's); the
    /// core already timed the ladder in the replica's state.
    fn kill(&self, pid: u32);
}

/// What the actor does when the core asks it to write the RAM-needs ledger
/// out (`Effect::PersistRamNeeds`, rule R4.4). The hook runs on a blocking
/// task with [`crate::bounds::MACHINE_READ_WAIT`]; its failure
/// comes back to the core as `Event::PersistFailed`, which the core only logs
/// (rule R4.4).
pub trait PersistHook: Send + Sync + 'static {
    /// Write the ledger; `Err(reason)` says why it could not be written.
    ///
    /// # Errors
    ///
    /// The reason the write failed, reported onward as `Event::PersistFailed`.
    fn persist(&self, needs: &RamNeeds) -> Result<(), String>;
}

/// The accounting seam (TM10b-2a): where the server's totals books take each
/// accounted request and each totals reset, in the order the core emitted
/// them (`Effect::RequestAccounted`, `Effect::TotalsReset`). The actor calls
/// it on its own loop, so neither call may block: hand the work to a task.
pub trait AccountingHook: Send + Sync {
    /// A request accounted as `model`'s history row `number`.
    fn accounted(&self, model: &str, number: u64, generation: Option<Generation>, summary: &RequestSummary);
    /// `model`'s totals were reset; `ticket` names the route's wait.
    fn totals_reset(&self, model: &str, ticket: u64);
}

/// The actor's machine seams: how it kills, how it persists and where the
/// totals books take accounted requests. They are the effects the actor
/// cannot do through a [`ReplicaBackend`] or the
/// [`flowtilla_hw::hardware::Hardware`] reader.
#[derive(Clone)]
pub struct Hooks {
    /// The kill seam (`Effect::Kill`).
    pub kill: Arc<dyn KillHook>,
    /// The ledger seam (`Effect::PersistRamNeeds`).
    pub persist: Arc<dyn PersistHook>,
    /// The accounting seam (`Effect::RequestAccounted`, `Effect::TotalsReset`).
    pub accounting: Arc<dyn AccountingHook>,
}

/// An accounting hook that only logs: the stand-in until the server wires its
/// totals registry.
struct LogAccounting;

impl AccountingHook for LogAccounting {
    fn accounted(&self, model: &str, number: u64, _generation: Option<Generation>, _summary: &RequestSummary) {
        tracing::debug!("no accounting hook is wired; {model} request {number} was only logged");
    }

    fn totals_reset(&self, model: &str, _ticket: u64) {
        tracing::warn!("no accounting hook is wired; the totals reset of {model} was only logged");
    }
}

/// A kill hook that only logs: the stand-in until the server wires real
/// signals (task 12b's supervision ladder).
struct LogKill;

impl KillHook for LogKill {
    fn kill(&self, pid: u32) {
        tracing::warn!("no kill hook is wired; process {pid} was only logged");
    }
}

/// A persist hook that only logs: the stand-in until the server wires
/// `ram-needs.json` (rule R4.4's file lives in the start-up wiring).
struct LogPersist;

impl PersistHook for LogPersist {
    fn persist(&self, _needs: &RamNeeds) -> Result<(), String> {
        tracing::warn!("no persist hook is wired; the RAM-needs ledger was not written");
        Ok(())
    }
}

impl Hooks {
    /// Hooks that only log, for a router run without the machine seams.
    #[must_use]
    pub fn logging() -> Self {
        Self {
            kill: Arc::new(LogKill),
            persist: Arc::new(LogPersist),
            accounting: Arc::new(LogAccounting),
        }
    }
}

/// Wraps a future so a panic in it is a value, not a lost task: design.md
/// §3.3 sends the core `OpDone {op, Err(Panicked)}` for a panicking effect
/// task, and the core's op state machine takes its failure transition. The
/// panic itself still reaches the console through the default hook.
pub(crate) struct CatchPanic<F> {
    inner: Option<Pin<Box<F>>>,
}

impl<F> CatchPanic<F> {
    pub(crate) fn new(inner: F) -> Self {
        Self {
            inner: Some(Box::pin(inner)),
        }
    }
}

impl<F: Future> Future for CatchPanic<F> {
    /// The inner future's output, or `Err(())` if polling it panicked.
    type Output = Result<F::Output, ()>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        let Some(inner) = this.inner.as_mut() else {
            // Polling after completion: only a broken caller does this.
            return Poll::Ready(Err(()));
        };
        match catch_unwind(AssertUnwindSafe(|| inner.as_mut().poll(cx))) {
            Ok(Poll::Ready(value)) => {
                this.inner = None;
                Poll::Ready(Ok(value))
            }
            Ok(Poll::Pending) => Poll::Pending,
            Err(_panic) => {
                this.inner = None;
                Poll::Ready(Err(()))
            }
        }
    }
}

/// The message an op overrun is reported with. It follows `dispatch`'s own
/// overrun mapping (the core reports a swept op as `Outcome::EngineStuck`
/// because [`Outcome`] has no `TimedOut` variant): the engine did not answer
/// and could not be ended.
const OP_OVERRUN: &str = "the actor ran the op past its deadline and stopped the effect task";

/// Why a park the machine's RAM books refused says what it said.
const PARK_REFUSAL: &str = "the RAM room check refused the parked state";

/// The actor's answer to a park or a sleep that measured itself: the core's
/// `OpResult` for this backend answer (rule S7's park, E1's sleep).
#[must_use]
pub(crate) fn map_park_outcome(outcome: ParkOutcome) -> OpResult {
    match outcome {
        // An engine without a readable held-RAM figure parks without one
        // (rule R3.2's unmeasured engine): 0 records "no figure", so no RAM
        // number is guessed for it (M3).
        ParkOutcome::Parked(parked) => OpResult::Parked {
            held_mib: parked.ram_mib.unwrap_or(0),
        },
        // A sleep that slept completed its op; a `Slept` from a `Park` (a
        // backend that slept instead of parking) completes it the same way.
        ParkOutcome::Slept => OpResult::Done,
        ParkOutcome::Refused => OpResult::Refused(PARK_REFUSAL.to_string()),
        ParkOutcome::Busy => OpResult::Busy,
    }
}

/// Maps one backend error onto what the core takes as an op's end: two errors
/// are answers, not failures ([`EngineError::Unsupported`] and
/// [`EngineError::Busy`] are `OpResult` variants the rules read), and the
/// rest name the rule's outcome (`flowtilla_engine::outcome`'s doc: "the
/// errors the rules name" are the core's [`Outcome`]; the actor maps between
/// the two vocabularies).
pub(crate) fn map_engine_error(error: EngineError) -> Result<OpResult, Outcome> {
    match error {
        EngineError::Unsupported(_op) => Ok(OpResult::Unsupported),
        EngineError::Busy => Ok(OpResult::Busy),
        // The start failed: the engine never served and its process is the
        // story (F2 reports a failed start as the model having died).
        EngineError::Start(message) => Err(Outcome::EngineDied { message }),
        EngineError::Died { note } => Err(Outcome::EngineDied { message: note }),
        // Survived QUIT/TERM/KILL, or its bound ran out with a process the
        // actor cannot end: both are the core's `EngineStuck` (dispatch's own
        // op overrun answers the same way, for the same reason).
        EngineError::Stuck { pid } => Err(Outcome::EngineStuck {
            message: EngineError::Stuck { pid }.to_string(),
        }),
        EngineError::TimedOut { op, after_s } => Err(Outcome::EngineStuck {
            message: EngineError::TimedOut { op, after_s }.to_string(),
        }),
        // A wake the cards refuse keeps the engine parked: that is the GPU
        // being busy, which is exactly what the message says (R3.3). The cards
        // refused the *wake*, not the engine: `engine_refused` stays false so
        // the fold leaves the engine asleep and fails the turns.
        EngineError::WakeBlocked { short } => Err(Outcome::GpuBusy {
            message: EngineError::WakeBlocked { short }.to_string(),
            engine_refused: false,
        }),
        // The engine is asleep or going to sleep: the backend refused this
        // request without writing it to the engine (basalt @ 0db0a4faa,
        // serve/service.py 489-490: the service holds the request in its FIFO
        // and wakes the engine first). An alive refusal, so the `WakeBlocked`
        // family's `GpuBusy` answers it - and `OpResult::Busy` would be wrong:
        // that asserts the engine answered "busy", which the rules retry. It is
        // never retried here (bounded by construction); TODO(LC5): wake then
        // retry. `engine_refused` is false: the engine refused nothing, it
        // simply sleeps.
        EngineError::Asleep => Err(Outcome::GpuBusy {
            message: EngineError::Asleep.to_string(),
            engine_refused: false,
        }),
        // new (LB3): the live engine refused *this* op with an error, so this is
        // not a death and must not read as one. The `Ok(OpResult::Busy)` and
        // `Ok(OpResult::Unsupported)` arms do not fit: they assert the engine
        // answered "busy"/"unsupported" (which the rules retry or skip) and drop
        // the reason. `Outcome::GpuBusy` is the alive-refusal the `WakeBlocked`
        // arm already uses, and the API maps it to the very 503 `server_error`
        // without the restart hint `EngineDied` maps to beside it (`errors.rs`),
        // so the message survives to the client unchanged. `engine_refused` is
        // the one thing this arm sets that `WakeBlocked` does not: the engine was
        // alive and refused *this* op, which is Python's `_wake` falling through
        // to "loading it again" rather than re-raising `GpuBusy`
        // (`serve/service.py` L801-803). `sleep::fold`'s `fold_wake` reads it to
        // end the engine through `schedule::fail::open_unload` and let the next
        // pass start it again with weights, where a wake the cards blocked leaves
        // the engine asleep and fails its turns.
        EngineError::Failed { message, .. } => Err(Outcome::GpuBusy {
            message,
            engine_refused: true,
        }),
        // A context refusal is a generation error: a live engine's answer
        // to *this* request, never a death or a start failure. Generation
        // errors never pass here - control ops never produce one - and if
        // one did, `engine_refused` stays false so `sleep::fold`'s
        // `fold_wake` treats it as a plain refusal and never ends the
        // engine through an unload/reload.
        EngineError::ContextOverflow { message, .. } => Err(Outcome::GpuBusy {
            message,
            engine_refused: false,
        }),
    }
}

/// The error an op whose actor-side timer ran out is reported with.
#[must_use]
pub(crate) fn op_overrun(op: &str) -> Outcome {
    Outcome::EngineStuck {
        message: format!("{OP_OVERRUN}: {op}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hook run la4-hk: `map_engine_error` reads `EngineError::Asleep` as the
    /// alive refusal it is: `Err(Outcome::GpuBusy)` with `engine_refused:
    /// false`, never `OpResult::Busy`. The test lives in this module, not in
    /// `tests/asleep_bounded.rs`, because `map_engine_error` is `pub(crate)`
    /// and no integration test can reach it (la4-hk brief).
    /// A generation error never reaches a control op, but if one did it
    /// must not end the engine: `engine_refused` stays false, so
    /// `sleep::fold`'s `fold_wake` leaves the engine asleep and never
    /// unloads/reloads it for a request's own context refusal.
    #[test]
    fn context_overflow_is_a_plain_refusal_the_engine_never_refused() {
        assert!(
            matches!(
                map_engine_error(EngineError::ContextOverflow {
                    prompt: 5200,
                    context: 4096,
                    max_new: None,
                    message: "too long".to_string(),
                }),
                Err(Outcome::GpuBusy {
                    engine_refused: false,
                    ..
                })
            ),
            "ContextOverflow must be an Err GpuBusy whose engine_refused is false"
        );
    }

    #[test]
    fn asleep_is_an_alive_refusal_the_engine_itself_never_refused() {
        assert!(
            matches!(
                map_engine_error(EngineError::Asleep),
                Err(Outcome::GpuBusy {
                    engine_refused: false,
                    ..
                })
            ),
            "Asleep must be an Err GpuBusy whose engine_refused is false"
        );
    }
}
