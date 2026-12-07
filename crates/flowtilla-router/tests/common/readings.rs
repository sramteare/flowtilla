//! The paused-clock reading guards, shared by the actor-level tests that wait
//! on a pid reading (`actor_pid.rs`, `ds_holds_fixes.rs`).
//!
//! Each test binary compiles its own copy of `common`, and uses a part of it.
#![allow(
    dead_code,
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CardReading, Hardware, HwError, PidIdentity};
use flowtilla_router::actor::{ReplyWaiter, RouterError, RouterHandle};
use flowtilla_router::bounds::HOLDER_BEAT;
use flowtilla_router::core::types::{Card, Reply, Views};

use super::drive;

// ---------------------------------------------- the paused-clock reading guards ----
//
// The actor reads pids on a blocking-pool thread under a `PID_PROBE_WAIT`
// bound (`src/actor/core_task.rs` `spawn_pid_probe`/`read_holders`), and on
// tokio's paused clock that bound runs on VIRTUAL time. When every task is
// parked tokio auto-advances the clock straight to the next timer (tokio
// `park_thread_timeout`: park with a zero timeout and advance unless woken -
// a `spawn_blocking` task still running on a pool thread is not work the
// scheduler waits for). A test that PARKS while a reading is in flight
// therefore lets the clock jump over the bound: the reading is dropped as
// the unreadable pid (`None` -> `holds::UNVERIFIABLE_START`) or the beat
// overruns, and the booking/beat goes the other way. Under machine load the
// pool thread starts or finishes the read late enough for the jump to win -
// the flake (reproduced deterministically by
// `a_reused_holder_pid_with_slow_pid_reads` in `actor_pid.rs`: 150 ms real
// reads, parked waits, failing in 0.30 s of wall time - the clock jumped
// without ever waiting for the reads).
//
// The helpers below never park while a reading may be in flight: they spin
// with `yield_now` (a yielded task keeps the runtime busy, so the clock stays
// frozen) until the reading has finished and landed on REAL time, however
// long the pool thread takes.

/// How long a spinning helper waits in real time before calling a reading or
/// a routed reply lost: far past any blocking-pool delay on a loaded box, and
/// it fails by naming the helper instead of hanging.
pub const READ_WAIT: Duration = Duration::from_secs(30);

/// Poll `future` exactly once with a no-op waker: `Some` when ready, `None`
/// when pending - never a park, which is the whole point (the spin re-polls,
/// so a lost wakeup is not one).
fn poll_once<F>(future: &mut F) -> Option<F::Output>
where
    F: Future + Unpin,
{
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    if let Poll::Ready(value) = std::pin::Pin::new(future).poll(&mut cx) {
        Some(value)
    } else {
        None
    }
}

/// The pid reads of a [`FakeHardware`] on the raw metal of the blocking pool:
/// an optional real-time delay in front of every read (what a loaded machine
/// does to `spawn_blocking`), and a count of the reads in flight.
pub struct ScriptedMachine {
    fake: FakeHardware,
    read_delay: Duration,
    in_flight: AtomicUsize,
}

/// Keeps the in-flight count balanced on every exit of a read.
struct InFlight<'a>(&'a AtomicUsize);

impl<'a> InFlight<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::SeqCst);
        Self(counter)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl ScriptedMachine {
    pub fn with_read_delay(delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            fake: FakeHardware::new(),
            read_delay: delay,
            in_flight: AtomicUsize::new(0),
        })
    }

    pub fn set_pid_identity(&self, pid: u32, start_time_ticks: u64) {
        self.fake.set_pid_identity(pid, start_time_ticks);
    }

    pub fn pid_reads(&self) -> u64 {
        self.fake.counts().pid_identity
    }

    pub fn reads_in_flight(&self) -> usize {
        self.in_flight.load(Ordering::SeqCst)
    }
}

impl Hardware for ScriptedMachine {
    fn card_count(&self) -> Result<u32, HwError> {
        self.fake.card_count()
    }

    fn cards(&self) -> Result<Vec<CardReading>, HwError> {
        self.fake.cards()
    }

    fn available_ram_mib(&self) -> Result<u64, HwError> {
        self.fake.available_ram_mib()
    }

    fn pid_memory_mib(&self, pid: u32) -> Result<Option<u64>, HwError> {
        self.fake.pid_memory_mib(pid)
    }

    fn pid_identity(&self, pid: u32) -> Result<Option<PidIdentity>, HwError> {
        let _counted = InFlight::enter(&self.in_flight);
        if !self.read_delay.is_zero() {
            std::thread::sleep(self.read_delay);
        }
        self.fake.pid_identity(pid)
    }
}

/// [`super::settle`] for waits whose answer rides a pid reading (the probe's
/// reply, the reap's answer, a reply the beat's reading decides): spin-yield
/// until the actor routes it instead of parking in a timeout - parking lets
/// the paused clock jump over the reading's bound while it waits (the guard
/// comment above). Only for answers that need no timer to arrive: every reply
/// this guards rides commands and readings, never a deadline.
pub async fn settle_reading(mut waiter: ReplyWaiter) -> Result<Reply, RouterError> {
    let until = std::time::Instant::now() + READ_WAIT;
    loop {
        if let Some(reply) = poll_once(&mut waiter) {
            return reply;
        }
        assert!(
            std::time::Instant::now() < until,
            "the actor never answered the waiter within {READ_WAIT:?} of real time"
        );
        tokio::task::yield_now().await;
    }
}

/// Spin (never park) until a pid read has started and every read that
/// started has finished and been acted on: wait for the read count to pass
/// `reads_before`, then for the in-flight count to fall back to zero, then
/// give the runtime passes to deliver the reading's report and process it.
pub async fn wait_for_reads(machine: &ScriptedMachine, reads_before: u64) {
    let until = std::time::Instant::now() + READ_WAIT;
    while machine.pid_reads() <= reads_before {
        assert!(
            std::time::Instant::now() < until,
            "the beat's read never started within {READ_WAIT:?} of real time"
        );
        tokio::task::yield_now().await;
    }
    while machine.reads_in_flight() > 0 {
        assert!(
            std::time::Instant::now() < until,
            "the beat's read never finished within {READ_WAIT:?} of real time"
        );
        tokio::task::yield_now().await;
    }
    drive().await;
}

/// Let the holder-pid beat read once (rules R2.3, R2.7): the clock runs to the
/// beat the actor armed, and the runtime gives the actor and the reading task
/// it spawned their passes. The beat re-arms on every `Tick` while a hold still
/// carries a pid, so a few rounds are enough for one reading to land. For
/// waits where no pid reading can be in flight (the holder has no pid, or the
/// reading's bound does not matter to the assertion): the clock runs to the
/// beat and the plain `drive` gives the passes. Where the assertion rides a
/// reading use [`beat_reading`] instead.
pub async fn beat() {
    for _ in 0..4 {
        tokio::time::advance(HOLDER_BEAT + Duration::from_millis(1)).await;
        drive().await;
    }
}

/// [`beat`] where the assertion rides the beat's READINGS: every round runs
/// the clock to the beat and then [`wait_for_reads`] spins until that beat's
/// reading has run on the blocking thread and landed, so a read that starts
/// late on a loaded box can never observe a machine state from after the
/// round (the pid-reuse race from the other side). The rounds must all be
/// rounds whose holds still carry a pid - once a round reaps the last
/// watched hold the beat disarms and the next round would have no read to
/// wait for.
pub async fn beat_reading(machine: &ScriptedMachine, rounds: usize) {
    for _ in 0..rounds {
        let before = machine.pid_reads();
        tokio::time::advance(HOLDER_BEAT + Duration::from_millis(1)).await;
        wait_for_reads(machine, before).await;
    }
}

/// Spin (never park) until the card carries no hold on the actor's own books,
/// read through `GET /v1/cards` ([`Views::Cards`], R2.9): the poll loop is
/// the waiter for a reap that leaves no reply of its own. The beat's reading
/// has already finished ([`wait_for_reads`]), so its `HolderExited` is on its
/// way to the actor, and the actor's `biased` select (`actor/core_task.rs`)
/// takes a queued report ahead of every later command - so the poll that
/// first answers "free" is one that followed the reap. This is the settled
/// check for "the beat ran and the actor acted on it", replacing a pass count
/// the loaded pool can outrun.
pub async fn wait_until_card_free(handle: &RouterHandle, card: Card) {
    let until = std::time::Instant::now() + READ_WAIT;
    loop {
        let waiter = handle.views(Views::Cards).expect("the bounded channel has room");
        let reply = settle_reading(waiter).await.expect("the read answers");
        let Reply::Cards(rows) = reply else {
            panic!("a cards read answers its rows, not {reply:?}");
        };
        if rows.iter().all(|row| row.card != card || row.reserved_by.is_none()) {
            return;
        }
        assert!(
            std::time::Instant::now() < until,
            "the hold on card {card} never went within {READ_WAIT:?} of real time"
        );
        tokio::task::yield_now().await;
    }
}
