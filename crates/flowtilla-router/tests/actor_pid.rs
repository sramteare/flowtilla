//! The router actor's pid readings (rules R2.2 steps 3 and 6, R2.3, R2.7): a
//! reserve that named a pid books and parks waiting for a reading, and while
//! any hold carries a pid somebody must read those pids again. Nothing in
//! production did either before this: the Core is pure and has no reader of
//! its own, so the reading is an effect ([`flowtilla_router::core::types::Effect::PidProbe`])
//! the actor runs through the machine seam and answers as
//! [`flowtilla_router::core::types::Event::PidLiveness`], and the holder-pid
//! beat re-reads every pid a hold carries every [`HOLDER_BEAT`] and reports the
//! process that is gone as
//! [`flowtilla_router::core::types::Event::HolderExited`].
//!
//! The Core-level half - the effect and the identity it carries - is pinned in
//! `tests/pid_probe.rs`; what is pinned here is the actor's half, end to end
//! through a [`RouterHandle`] and a [`FakeHardware`] that scripts the machine.
//!
//! Python: `serve/router.py` `_holder_alive` (L147-152), which the reserve
//! calls under its lock at step 6 (L980-981) and `_reap_holds` (L1158-1169)
//! calls for every hold with a pid; the beat is `HOLD_BEAT_S` (L41), the bound
//! `_hold_beat` (L1317-1320) puts on the worker's wait while a hold has a pid.

#![allow(
    clippy::doc_markdown,
    clippy::expect_used,
    clippy::too_many_lines,
    clippy::unwrap_used
)]

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::task::Poll;
use std::time::Duration;

use flowtilla_engine::fake::FakeBackend;
use flowtilla_hw::fake::FakeHardware;
use flowtilla_hw::hardware::{CardReading, Hardware, HwError, PidIdentity};
use flowtilla_router::actor::ReplicaBackend;
use flowtilla_router::actor::{Hooks, ReplyWaiter, Router, RouterError, RouterHandle};
use flowtilla_router::bounds::HOLDER_BEAT;
use flowtilla_router::core::state::{Config, Core, Placement};
use flowtilla_router::core::types::{Card, ModelId, ReplicaId, Reply, ReserveAnswer, Views};

mod common;

use common::{cards, cold_replica, drive, registered_model, resident, settle};

/// A co-resident router over a scripted machine (R2.2 step 5 needs it on).
fn spawn(core: Core, machine: Arc<dyn Hardware>) -> RouterHandle {
    Router::spawn(core, BTreeMap::new(), Some(machine), Hooks::logging())
}

/// The pid reads of a [`FakeHardware`] on the raw metal of the blocking pool:
/// an optional real-time delay in front of every read (what a loaded machine
/// does to `spawn_blocking`), and a count of the reads in flight.
struct ScriptedMachine {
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
    fn with_read_delay(delay: Duration) -> Arc<Self> {
        Arc::new(Self {
            fake: FakeHardware::new(),
            read_delay: delay,
            in_flight: AtomicUsize::new(0),
        })
    }

    fn set_pid_identity(&self, pid: u32, start_time_ticks: u64) {
        self.fake.set_pid_identity(pid, start_time_ticks);
    }

    fn pid_reads(&self) -> u64 {
        self.fake.counts().pid_identity
    }

    fn reads_in_flight(&self) -> usize {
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

/// A model whose one placement and one engine stand on `card` (P1, R1.5): the
/// shape `test_a_dead_holder_lets_its_card_go_before_the_next_request` pins -
/// the model is servable on that card and nowhere else.
fn pinned(core: &mut Core, name: &str, card: Card) -> (ModelId, ReplicaId) {
    let model = core.next_model();
    let placement = core.next_placement();
    core.placements.insert(
        placement,
        Placement {
            group: 0,
            cards: Some(BTreeSet::from([card])),
            gpu_mode: None,
        },
    );
    let replica = cold_replica(core, model, Some(BTreeSet::from([card])));
    registered_model(core, name, model, vec![replica], vec![placement]);
    (model, replica)
}

/// Let the holder-pid beat read once (rules R2.3, R2.7): the clock runs to the
/// beat the actor armed, and the runtime gives the actor and the reading task
/// it spawned their passes. The beat re-arms on every `Tick` while a hold still
/// carries a pid, so a few rounds are enough for one reading to land.
/// [`beat`] for waits where no pid reading can be in flight (the holder has no
/// pid, or the reading's bound does not matter to the assertion): the clock
/// runs to the beat and the plain `drive` gives the passes. Where the
/// assertion rides a reading use [`beat_reading`] instead.
async fn beat() {
    for _ in 0..4 {
        tokio::time::advance(HOLDER_BEAT + Duration::from_millis(1)).await;
        drive().await;
    }
}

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
// `a_reused_holder_pid_with_slow_pid_reads`: 150 ms real reads, parked
// waits, failing in 0.30 s of wall time - the clock jumped without ever
// waiting for the reads).
//
// The helpers below never park while a reading may be in flight: they spin
// with `yield_now` (a yielded task keeps the runtime busy, so the clock stays
// frozen) until the reading has finished and landed on REAL time, however
// long the pool thread takes.

/// How long a spinning helper waits in real time before calling a reading or
/// a routed reply lost: far past any blocking-pool delay on a loaded box, and
/// it fails by naming the helper instead of hanging.
const READ_WAIT: Duration = Duration::from_secs(30);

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

/// [`settle`] for waits whose answer rides a pid reading (the probe's reply,
/// the reap's answer, a reply the beat's reading decides): spin-yield until
/// the actor routes it instead of parking in a timeout - parking lets the
/// paused clock jump over the reading's bound while it waits (the guard
/// comment above). Only for answers that need no timer to arrive: every
/// reply in this file rides commands and readings, never a deadline.
async fn settle_reading(mut waiter: ReplyWaiter) -> Result<Reply, RouterError> {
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
async fn wait_for_reads(machine: &ScriptedMachine, reads_before: u64) {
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

/// [`beat`] where the assertion rides the beat's READINGS: every round runs
/// the clock to the beat and then [`wait_for_reads`] spins until that beat's
/// reading has run on the blocking thread and landed, so a read that starts
/// late on a loaded box can never observe a machine state from after the
/// round (the pid-reuse race from the other side). The rounds must all be
/// rounds whose holds still carry a pid - once a round reaps the last
/// watched hold the beat disarms and the next round would have no read to
/// wait for.
async fn beat_reading(machine: &ScriptedMachine, rounds: usize) {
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
async fn wait_until_card_free(handle: &RouterHandle, card: Card) {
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

/// The answer of a `Reply::Reserved`, or the panic that names what arrived
/// instead: a reserve is answered with its booking and nothing else.
fn reserved_of(reply: Reply) -> ReserveAnswer {
    let Reply::Reserved { answer, .. } = reply else {
        panic!("a reserve answers with its booking, not {reply:?}");
    };
    answer
}

/// A reserve for a dead pid is refused end to end (rule R2.2 step 6): the
/// booking parks waiting for the reading, the actor reads the pid through the
/// machine seam, and the reading that says the process is gone answers the POST
/// with the refusal - and leaves nothing booked (all or nothing).
///
/// Python: tests/test_router.py::CardReserve::test_a_reserve_with_a_pid_psutil_says_is_not_running_is_400
/// adapted: the Python patches `psutil.pid_exists` to `False` for the whole
/// call; the Rust reads the pid through the seam, so the fake scripts no such
/// process (`FakeHardware::pid_identity` answers `Ok(None)`, a pid the reader
/// can no longer find) and the refusal arrives on the reply waiter instead of
/// in the POST's own return.
#[tokio::test(start_paused = true)]
async fn a_reserve_for_a_dead_pid_is_refused_end_to_end() {
    let machine = Arc::new(FakeHardware::new());
    let handle = spawn(
        Core::new(Config {
            co_resident: true,
            ..Config::default()
        }),
        machine.clone(),
    );

    let turn = handle.ids().next_turn();
    let waiter = handle
        .reserve(turn, vec![1], "seedvr2".to_string(), Some(4242))
        .expect("the bounded channel has room");
    drive().await;

    // `settle_reading`: the refusal IS the reading (R2.2 step 6), so the wait
    // must not park the runtime over the probe's bound - a probe the paused
    // clock timed out is the unreadable pid, taken as alive, and the answer
    // would come back `Ok` instead.
    let reply = settle_reading(waiter).await.expect("the refused reserve answers");
    let Reply::Reserved { answer, .. } = reply else {
        panic!("a reserve answers with its booking, not {reply:?}");
    };
    let ReserveAnswer::Invalid { message } = answer else {
        panic!("a dead pid is refused, not {answer:?}");
    };
    assert!(
        message.contains("pid 4242 is not running"),
        "the refusal names the pid the way the Python's does: {message}"
    );

    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(stopped.holds.is_empty(), "the refusal books nothing (R2.2)");
    assert!(
        machine.counts().pid_identity >= 1,
        "the actor read the pid it was asked about"
    );
}

/// Python: tests/test_router.py::CardReserve::test_a_dead_holder_lets_its_hold_go
/// adapted: the Python's worker notices the dead holder on its pass and B's
/// *next* turn is the one that goes; the Rust actor's holder-pid beat reads
/// every pid a hold carries every `HOLDER_BEAT` and reports the process that is
/// gone, and the turn that goes is the one queued behind the hold's preload
/// turn - which the terminal move takes out of the queue with the hold (S4: the
/// head alone decides, so while the hold stands nothing behind it is served).
/// What the Python then asserts is ported as it stands: B was never taken for
/// the dead holder.
#[tokio::test(start_paused = true)]
async fn a_holder_that_exits_is_reaped_and_the_waiting_turn_proceeds() {
    let machine = Arc::new(FakeHardware::new());
    machine.set_pid_identity(100, 5);
    let mut core = Core::new(Config {
        co_resident: true,
        ..Config::default()
    });
    // B stands on card 1 with a turn running, so the hold booked on that card
    // waits for it (R2.3) instead of draining: the books hold it, and its
    // preload turn holds the head of the queue.
    let (b, b_replica) = resident(&mut core, "B", cards(&[1]));
    // E is servable on card 0, and nothing but the queue's head keeps it.
    let (e, e_replica) = pinned(&mut core, "E", 0);
    let engine = Arc::new(FakeBackend::builder("E").build());
    let mut backends: BTreeMap<ReplicaId, Arc<dyn ReplicaBackend>> = BTreeMap::new();
    backends.insert(e_replica, engine);
    let handle = Router::spawn(core, backends, Some(machine.clone()), Hooks::logging());

    let running = handle.ids().next_turn();
    let running_waiter = handle
        .join(running, b, true, false, None, String::new())
        .expect("the bounded channel has room");
    drive().await;
    assert_eq!(
        settle(running_waiter).await.expect("B's turn is answered"),
        Reply::Granted {
            turn: running,
            replica: b_replica
        },
        "B is running, so the hold behind it waits"
    );

    // The reserve names the holder's process: it books and parks waiting for the
    // reading (R2.2 step 6), the reading confirms the identity (M2), and the
    // drain then waits for B's turn - so the booking stands and no answer is due.
    let turn = handle.ids().next_turn();
    let mut booked = handle
        .reserve(turn, vec![1], "x".to_string(), Some(100))
        .expect("the bounded channel has room");
    drive().await;
    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut booked)
            .await
            .is_err(),
        "the hold waits for B's running turn, so the POST has no answer yet"
    );

    // The turn behind the hold waits with it.
    let waiting = handle.ids().next_turn();
    let mut queued = handle
        .join(waiting, e, true, false, None, String::new())
        .expect("the bounded channel has room");
    drive().await;
    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut queued)
            .await
            .is_err(),
        "the head of the queue is the hold's preload turn, so nothing behind it is served"
    );

    // The holder's process goes, and the beat reads it.
    machine.remove_pid(100);
    beat().await;

    // The reap answers the reserve that waited on the hold (R2.5: a `reaped`
    // hold answers 409 `released` naming the reaping). `settle_reading`: the
    // beat's reading is what reaps, and a parked wait here would let the
    // paused clock time that reading out; spinning keeps the clock frozen and
    // the read lands on real time. (The waiting turn's grant below rides the
    // load path, not a reading - by then the beat is disarmed and no read is
    // in flight, so the parked auto-advance is the helper this needs.)
    let answer = reserved_of(settle_reading(booked).await.expect("the reap answers the reserve"));
    assert!(
        matches!(&answer, ReserveAnswer::Released(why) if why == "reaped"),
        "a hold reaped because its holder exited answers the reserve waiting on it: {answer:?}"
    );

    // ... and the turn behind it proceeds.
    assert_eq!(
        settle(queued).await.expect("the waiting turn is answered"),
        Reply::Granted {
            turn: waiting,
            replica: e_replica
        },
        "the hold went with its holder, so the turn behind it is served"
    );

    let stopped = handle.stop().await.expect("the actor stops on request");
    assert!(
        stopped.residents.contains(&b) && stopped.residents.contains(&e),
        "B was never taken for the dead holder, and E loaded: {:?}",
        stopped.residents
    );
    assert!(
        machine.counts().pid_identity >= 2,
        "the probe read the pid and the beat read it again: {}",
        machine.counts().pid_identity
    );
}

/// Python: adapted: no `test_router.py` test reaps across a pid reuse (`_reap_holds`
/// asks `psutil.pid_exists` by pid alone); rule R2.7 and `Hold::pid`'s identity
/// (M2) do. The actor's beat is where the start time is read, so a hold whose
/// pid now belongs to another process is reported as an exit and reaped - while
/// one whose start time did not move is the same process and is left alone.
#[tokio::test(start_paused = true)]
async fn a_reused_holder_pid_counts_as_an_exit() {
    // The machine sees the pid reads counted, so the waits below can spin
    // until a reading has finished instead of parking over its bound (the
    // guard comment above; the plain `FakeHardware` cannot say when its read
    // is done, and reads here are fast - the load this guards is the runtime
    // being parked, not the read being slow).
    let machine = ScriptedMachine::with_read_delay(Duration::ZERO);
    machine.set_pid_identity(100, 5);
    let handle = spawn(
        Core::new(Config {
            co_resident: true,
            ..Config::default()
        }),
        machine.clone(),
    );

    // The reserve names the holder's process; the reading confirms it and the
    // booking lands on the card (R2.2 step 6, R2.4 step 3). `settle_reading`:
    // the answer IS the reading, and a hold stamped by a timed-out (so
    // unverifiable) probe would never be reaped for a moved start time below.
    let turn = handle.ids().next_turn();
    let booked = handle
        .reserve(turn, vec![1], "x".to_string(), Some(100))
        .expect("the bounded channel has room");
    drive().await;
    let answer = reserved_of(settle_reading(booked).await.expect("the reserve answers"));
    assert!(
        matches!(answer, ReserveAnswer::Ok),
        "the reading let the booking stand: {answer:?}"
    );

    // A beat that reads the same process finds nothing gone: the card is x's.
    // `beat_reading` waits for each round's reading to land before the clock
    // moves again, so no beat of this phase can run late enough to read the
    // NEXT identity the phase below scripts.
    beat_reading(&machine, 4).await;
    let turn = handle.ids().next_turn();
    let same = handle
        .reserve(turn, vec![1], "y".to_string(), None)
        .expect("the bounded channel has room");
    let answer = reserved_of(settle_reading(same).await.expect("the card is still x's"));
    assert!(
        matches!(&answer, ReserveAnswer::Held(holder) if holder == "x"),
        "a pid whose start time did not move is the same process: {answer:?}"
    );

    // The same pid, another start time: the process the hold stamped is gone,
    // and the beat reports it as an exit. One strict round: the hold still
    // stands while this round's `Tick` fires, so its reading must run and
    // finish. The report it sends reaps with no reply of its own, so
    // `wait_until_card_free` reads the actor's books until the reap has
    // landed. (More rounds would have no read to wait for: the reap disarms
    // the beat.)
    machine.set_pid_identity(100, 9);
    beat_reading(&machine, 1).await;
    wait_until_card_free(&handle, 1).await;
    let turn = handle.ids().next_turn();
    let reused = handle
        .reserve(turn, vec![1], "y".to_string(), None)
        .expect("the bounded channel has room");
    let answer = reserved_of(settle_reading(reused).await.expect("the reused pid reaped the holder"));
    assert!(
        !matches!(answer, ReserveAnswer::Held(_)),
        "a reused pid is a different process, so the hold went (R2.7): {answer:?}"
    );
}

/// Python: adapted: no `test_router.py` test names this arm - it is the router's
/// own reply routing (`ReplyRouter::route`, `Reply::Reserved`), and the review's
/// probe for it is "a release cancelling a waiting reserve". Read at the actor
/// level: a release is a command with a waiter of its own, and the hold it takes
/// out of the books answers the reserve waiting on it inside the same event
/// (`holds::release` -> `hold_to` -> `reply::settle`, R2.5). That answer names
/// the reserve's hold and goes to the reserve's waiter; the release's own waiter
/// gets the release's answer, and never the reserve's - a `Reply::Reserved` with
/// no key is dropped and logged, never handed to `self.current`, which here is
/// the release's sender.
///
/// No pid is named, so no reading runs on a blocking thread: there is no
/// `PID_PROBE_WAIT` bound for the paused clock to jump over, and the plain
/// `settle`/`drive` are safe here (the pattern the reading guards above exist
/// for does not occur).
#[tokio::test(start_paused = true)]
async fn a_reserve_answer_never_reaches_another_command_s_waiter() {
    let mut core = Core::new(Config {
        co_resident: true,
        ..Config::default()
    });
    // B stands on card 1 with a turn running, so the hold booked on that card
    // waits for it (R2.3) and the reserve behind it is still waiting when the
    // release comes: the answer is due inside the release's own event.
    let (b, _b_replica) = resident(&mut core, "B", cards(&[1]));
    let handle = spawn(core, Arc::new(FakeHardware::new()));

    let running = handle.ids().next_turn();
    let running_waiter = handle
        .join(running, b, true, false, None, String::new())
        .expect("the bounded channel has room");
    drive().await;
    assert!(
        matches!(
            settle(running_waiter).await.expect("B's turn is answered"),
            Reply::Granted { .. }
        ),
        "B is running, so the hold behind it waits"
    );

    let turn = handle.ids().next_turn();
    let mut booked = handle
        .reserve(turn, vec![1], "x".to_string(), None)
        .expect("the bounded channel has room");
    drive().await;
    assert!(
        tokio::time::timeout(Duration::from_millis(200), &mut booked)
            .await
            .is_err(),
        "the hold waits for B's running turn, so the reserve is still waiting"
    );

    // The release cancels the waiting reserve inside its own event.
    let released = handle.release(vec![1], None).expect("the bounded channel has room");
    drive().await;

    assert_eq!(
        settle(released).await.expect("the release answers"),
        Reply::Released {
            cards: vec![1],
            held_by: None
        },
        "the release's own answer, and not the reserve's"
    );
    let answer = reserved_of(settle(booked).await.expect("the cancelled reserve answers"));
    assert!(
        matches!(&answer, ReserveAnswer::Released(why) if why == "released"),
        "the reserve waiting on the released hold is answered by its own hold: {answer:?}"
    );
}

/// The flake pinned: `a_reused_holder_pid_counts_as_an_exit` run on a machine
/// whose pid reads take 150 ms of REAL time on the blocking-pool thread -
/// what a loaded box does to every read. On the test's OLD shape (a parked
/// `settle`, the plain `beat`) this failed every time: while the test waited
/// parked on a reply, the current-thread runtime had nothing runnable but the
/// probe's `PID_PROBE_WAIT` timer, tokio auto-advanced the paused clock to it
/// (tokio `park_thread_timeout`), the reading was dropped as unverifiable,
/// the reused pid was never recognized - and it all ended in 0.30 s of wall
/// time without ever waiting for a single read. With the reading guards
/// (spins, never parks) the reads complete on real time and the scenario
/// lands, delay or no delay.
#[tokio::test(start_paused = true)]
async fn a_reused_holder_pid_with_slow_pid_reads() {
    let machine = ScriptedMachine::with_read_delay(Duration::from_millis(150));
    machine.set_pid_identity(100, 5);
    let handle = spawn(
        Core::new(Config {
            co_resident: true,
            ..Config::default()
        }),
        machine.clone(),
    );

    let turn = handle.ids().next_turn();
    let booked = handle
        .reserve(turn, vec![1], "x".to_string(), Some(100))
        .expect("the bounded channel has room");
    drive().await;
    let answer = reserved_of(settle_reading(booked).await.expect("the reserve answers"));
    assert!(
        matches!(answer, ReserveAnswer::Ok),
        "the reading let the booking stand: {answer:?}"
    );

    beat_reading(&machine, 4).await;
    let turn = handle.ids().next_turn();
    let same = handle
        .reserve(turn, vec![1], "y".to_string(), None)
        .expect("the bounded channel has room");
    let answer = reserved_of(settle_reading(same).await.expect("the card is still x's"));
    assert!(
        matches!(&answer, ReserveAnswer::Held(holder) if holder == "x"),
        "a pid whose start time did not move is the same process: {answer:?}"
    );

    machine.set_pid_identity(100, 9);
    beat_reading(&machine, 1).await;
    wait_until_card_free(&handle, 1).await;
    let turn = handle.ids().next_turn();
    let reused = handle
        .reserve(turn, vec![1], "y".to_string(), None)
        .expect("the bounded channel has room");
    let answer = reserved_of(settle_reading(reused).await.expect("the reused pid reaped the holder"));
    assert!(
        !matches!(answer, ReserveAnswer::Held(_)),
        "a reused pid is a different process, so the hold went (R2.7): {answer:?}"
    );
}
