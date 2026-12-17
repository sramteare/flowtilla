//! The card sampler (B3): the machine reader that keeps the router's card
//! view current (`docs/design.md` §3.4).
//!
//! `GET /v1/cards` reads the router's last [`Snapshot`] (`views::card_rows`),
//! and the only `Event::Hw` senders were the one boot reading `run` pushes
//! and the actor's on-demand `Effect::ReadRam` - so after models loaded, the
//! card view kept showing the boot free memory while the resident engines
//! held theirs. This module is the sampler §3.4 names: a task that reads the
//! machine on a fixed period - every card the reader lists, residents
//! included - and sends the reading to the actor as `Event::Hw`
//! ([`RouterHandle::hw`]), which refreshes the core's cards without deciding
//! anything (`choice::on_snapshot` and `ram::on_snapshot` answer no effect
//! but log lines).
//!
//! The sampler is the server's, not the core's and not telemetry's: NVML
//! never runs inside the core or on a handler (§3.4), the read rides a
//! blocking task under a bound as the actor's own machine read does
//! (`actor/core_task.rs`'s `Effect::ReadRam`), and it runs with
//! `FLOWTILLA_TELEMETRY=off` alike - the telemetry switch changes telemetry
//! only, so this task is wired beside the telemetry hub in `run`, never
//! through it. The telemetry sampler reads `card_stats` for `/metrics` and
//! never feeds the router; this one feeds the router and reads nothing else.
//!
//! The readings go to the actor as they are read - no
//! [`CachedReader`](flowtilla_hw::hardware::CachedReader) here: the sampler
//! IS the periodic re-read, and a cache younger than
//! [`FREE_CACHE_S`](flowtilla_hw::hardware::FREE_CACHE_S) would only freeze
//! the figures it is meant to keep current. The period stands at or under
//! [`FREE_CACHE_S`](flowtilla_hw::hardware::FREE_CACHE_S) (Python's
//! `FREE_CACHE_S = 2.0`, `serve/router.py` L38: how long a card's free MiB
//! is kept), so a card's figure in the view is never older than the Python's
//! cache allows.
//!
//! Python: `Router.card_state` (`serve/router.py` L1297-1315) asks
//! `self.free_vram(card)` (L401-408) - `vram.free_mib(card)`
//! (`serve/util/vram.py` L76-86: NVML's `memory.free >> 20`, `None` where
//! unreadable) - cached per card for `FREE_CACHE_S`. The view's `free_mib`
//! is the reader's own figure: an unreadable card stays `None` (the JSON
//! `null`), never zero.
//!
//! Stopping: the task ends at its next wait when the sampler is stopped
//! ([`CardsSampler::stop`], or dropped - [`CardsSampler`]'s `Drop` signals),
//! when the router is stopping ([`RouterHandle::stopping`]), or when the
//! actor is gone (`Event::Hw`'s send answers
//! [`RouterError::Closed`](flowtilla_router::api::RouterError::Closed)). No
//! reader outlives its server.

use std::sync::Arc;
use std::time::{Duration, Instant};

use flowtilla_hw::hardware::{Hardware, Snapshot};
use flowtilla_router::api::RouterHandle;
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

/// How often the sampler reads the machine and reports the reading: the
/// card view's figure is never older than this plus one read.
///
/// Python: the Python has no sampler for the card view - `card_state` reads
/// `free_vram` per card on demand, cached for `FREE_CACHE_S = 2.0` s
/// (`serve/router.py` L38, L401-408) - so the Rust period stands at or under
/// that cache age (design.md §3.4: "a sampler task reads `Hardware` on a
/// fixed period"). 1 s is the telemetry hub's own beat
/// (`telemetry::SAMPLE_PERIOD`): one NVML round of every card per second.
pub const CARDS_SAMPLE_PERIOD: Duration = Duration::from_secs(1);

/// The bound of one machine read the sampler waits for before it carries its
/// last snapshot on: the router's own machine read is bound the same way
/// (`MACHINE_READ_WAIT`, `flowtilla-router/src/bounds.rs`: 5 s, "past two
/// [`FREE_CACHE_S`](flowtilla_hw::hardware::FREE_CACHE_S) ages" - a reading
/// that arrived later could not be used anyway), and the sampler borrows the
/// same figure so one wedged NVML call costs one read, never the server. A
/// read that overruns its bound is left to finish on the blocking pool (the
/// telemetry sampler's rule, `telemetry/hw.rs`), and no second read starts
/// while it is out - a hung reader costs one blocking thread, never one per
/// tick.
pub const CARDS_READ_WAIT: Duration = Duration::from_secs(5);

/// One reading of `hardware` at `now`, composed the way
/// [`MachineReader::snapshot`](flowtilla_hw::hardware::MachineReader::snapshot)
/// composes it - the way `run`'s boot reading composes it (`first_snapshot`):
/// cards that cannot be read contribute none, RAM that cannot be read
/// contributes `None`, never an error of its own. A card the reader lists but
/// cannot price keeps its place with `free_mib: None` (the NVML reader's own
/// rule, `flowtilla-hw/src/nvml.rs`), which the card view answers as `null`.
#[must_use]
pub fn read_machine(hardware: &Arc<dyn Hardware>, now: Instant) -> Snapshot {
    Snapshot {
        taken_at: now,
        cards: hardware.cards().unwrap_or_default(),
        available_ram_mib: hardware.available_ram_mib().ok(),
    }
}

/// One read and report - the sampler's single step, factored out so a test
/// drives the refresh deterministically with a scripted reader (no period to
/// wait on): the reading goes to the actor as [`RouterHandle::hw`], the same
/// door the sampler's loop and the boot reading take.
///
/// The answer says whether the reading REACHED the actor: `false` once the
/// actor is gone ([`RouterError::Closed`](flowtilla_router::api::RouterError::Closed)),
/// which a caller reads as "nothing left to read for", never as a failed
/// machine.
pub fn sample_once(handle: &RouterHandle, hardware: &Arc<dyn Hardware>, now: Instant) -> bool {
    handle.hw(read_machine(hardware, now)).is_ok()
}

/// The card sampler: the stop signal and the task it started. Dropping it
/// signals the stop, so a sampler nobody stops still ends with its owner.
pub struct CardsSampler {
    /// The stop signal: `true` ends the task at its next wait; dropping the
    /// sender ends it too (the task's wait answers a closed channel).
    stop_tx: Option<watch::Sender<bool>>,
    /// The task, held so its end is provable: it ends at the next wait on
    /// the signal, on the router's stopping, or on the actor's gone.
    task: Option<JoinHandle<()>>,
}

impl CardsSampler {
    /// Start the sampler: one task that reads the machine every `period` and
    /// reports the reading as [`RouterHandle::hw`], until it is stopped, the
    /// router stops, or the actor is gone. Must be called from inside a tokio
    /// runtime (the task is spawned there; the read itself rides a blocking
    /// task, so a slow reader never holds a runtime thread).
    ///
    /// `period` is injectable for the tests (a short period drives the loop
    /// fast); production takes [`CARDS_SAMPLE_PERIOD`].
    #[must_use]
    pub fn spawn(handle: RouterHandle, hardware: Arc<dyn Hardware>, period: Duration) -> Self {
        let (stop_tx, mut stop_rx) = watch::channel(false);
        let task = tokio::spawn(async move {
            // The read that is still out - one that overran its bound: its
            // answer is taken at the next tick, and no second read starts
            // while it is out (the telemetry sampler's outstanding-read rule,
            // `telemetry/hw.rs`). `None` between reads.
            let mut outstanding: Option<mpsc::Receiver<Snapshot>> = None;
            loop {
                // The wait to the next tick or the stop, whichever first.
                let stopped = tokio::select! {
                    changed = stop_rx.changed() => stop_asked(&mut stop_rx, &changed),
                    () = tokio::time::sleep(period) => false,
                };
                // The stop, or the router's own stop (F11's `stopping`): no
                // reading is filed after either.
                if stopped || handle.stopping() {
                    break;
                }
                // The read that is still out: its answer goes now, and the
                // tick is over - a machine that answers slow answers slow
                // again, and the bound is what keeps the sampler moving.
                if let Some(mut rx) = outstanding.take() {
                    match rx.try_recv() {
                        Ok(snapshot) => {
                            if handle.hw(snapshot).is_err() {
                                break;
                            }
                        }
                        // Still out: keep the channel for the next tick.
                        Err(mpsc::error::TryRecvError::Empty) => {
                            outstanding = Some(rx);
                            tracing::debug!("the card reading is still out; this tick reads no more");
                            continue;
                        }
                        // The read task died without answering (its sender
                        // went with it): the tick is lost, the next one reads
                        // again.
                        Err(mpsc::error::TryRecvError::Disconnected) => {
                            tracing::error!("the card sampler's reading task died");
                        }
                    }
                    continue;
                }
                // The read, on a blocking task under the bound (the actor's
                // machine-read shape, `actor/core_task.rs`): NVML never runs
                // on a runtime thread. The answer rides a channel the sender
                // the blocking task owns alone, so a read that panics drops
                // the sender and the tick sees a dead reader, never a wait
                // for an answer that can never come. The stop ends the wait
                // for it too - a reader that outlives the stop is left to
                // finish, as the telemetry sampler's late read is.
                let (answer_tx, mut answer_rx) = mpsc::channel(1);
                let reader = Arc::clone(&hardware);
                let now = Instant::now();
                tokio::spawn(async move {
                    let read = tokio::task::spawn_blocking(move || read_machine(&reader, now));
                    match read.await {
                        Ok(snapshot) => {
                            let _ = answer_tx.send(snapshot).await;
                        }
                        Err(_died) => tracing::error!("the card sampler's reading task died"),
                    }
                });
                let stopped = tokio::select! {
                    answer = answer_rx.recv() => match answer {
                        // The reading to the actor - the same unbounded
                        // report door every `Event::Hw` rides, which never
                        // blocks and never answers busy. `Closed` is the
                        // actor gone: nothing is left to read for.
                        Some(snapshot) => handle.hw(snapshot).is_err(),
                        // The read task died without answering: the tick is
                        // lost, the next one reads again.
                        None => false,
                    },
                    () = tokio::time::sleep(CARDS_READ_WAIT) => {
                        // The read overran its bound: keep its channel, let
                        // the read finish on the blocking pool, and start no
                        // second read until it has.
                        outstanding = Some(answer_rx);
                        tracing::debug!(
                            "the card reading overran its bound; the router keeps its last snapshot"
                        );
                        false
                    }
                    changed = stop_rx.changed() => {
                        if stop_asked(&mut stop_rx, &changed) {
                            true
                        } else {
                            // The signal went away without saying stop (no
                            // sender ever sends `false`): carry on.
                            false
                        }
                    }
                };
                if stopped {
                    break;
                }
            }
        });
        Self {
            stop_tx: Some(stop_tx),
            task: Some(task),
        }
    }

    /// Signal the stop and join the task: the task ends at its next wait -
    /// at once between ticks, or with a read still out, which is left to
    /// finish on the blocking pool and owed to no one - so the join is at
    /// once, and the bound stands for a task a wedged runtime never polls
    /// (a stop that ran the bound out is said: the signal is filed either
    /// way, and the task ends with the runtime).
    pub async fn stop(mut self) {
        if let Some(stop_tx) = self.stop_tx.take() {
            let _ = stop_tx.send(true);
        }
        if let Some(task) = self.task.take() {
            if tokio::time::timeout(CARDS_READ_WAIT, task).await.is_err() {
                tracing::warn!("the card sampler did not end within its bound; it ends with the runtime");
            }
        }
    }
}

impl Drop for CardsSampler {
    fn drop(&mut self) {
        // The sampler nobody stops still ends with its owner: the sender
        // going away answers the task's wait closed.
        if let Some(stop_tx) = self.stop_tx.take() {
            let _ = stop_tx.send(true);
        }
    }
}

/// Whether a `stop_rx.changed()` outcome ends the loop: the sender gone -
/// the sampler was dropped - ends it at once; a changed value ends it only
/// when the value says stop.
fn stop_asked(rx: &mut watch::Receiver<bool>, changed: &Result<(), watch::error::RecvError>) -> bool {
    match changed {
        Err(_) => true,
        Ok(()) => *rx.borrow_and_update(),
    }
}
