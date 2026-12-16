//! The sleep family's book (R4, `logs/briefs/la4-r4-sleep.md`): what one backend
//! keeps between calls - the injected driver and footprint reader, the bound of
//! one control command, and the state of the sleep (`asleep`/`parked`/`info` in
//! Python's `ProcessEngine`). It lives apart from [`sleep`](super::sleep) because
//! [`life`](super::life) declares it as a field and [`sleep`](super::sleep) fills
//! it in: a module may keep both edges only one way (the cycles test).

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use tokio::sync::watch;

use crate::backend::Parked;
use crate::basalt::suspend::CheckpointDriver;

/// The injected per-card footprint reader: Python's `vram.process_by_gpu` (hw), as
/// `fn(pid) -> Vec<(card, mib)>` - the engine crate may not read the hardware
/// (integrator decision 3 of `logs/briefs/DESIGN-la4.md`).
pub type ParkedReader = Arc<dyn Fn(u32) -> Vec<(u32, u64)> + Send + Sync>;

/// The absent checkpoint driver (the default until a wiring installs one - the
/// real CUDA driver is [`suspend_cuda`](crate::basalt::suspend_cuda)'s `Driver`,
/// installed by the server): it answers as `suspend.py` does when `_driver()` is
/// `None` - nothing sleeps here, so `sleep`/`park` answer `Unsupported` exactly
/// as `Service.sleep` does when `engine.can_sleep()` is false.
#[derive(Clone, Copy, Debug)]
pub(super) struct NoCheckpointDriver;

impl CheckpointDriver for NoCheckpointDriver {
    fn available(&self) -> bool {
        false
    }

    fn suspend(&self, _pid: u32) -> Option<String> {
        Some("the driver cannot suspend a process here".to_string())
    }

    fn resume(&self, _pid: u32) -> Option<String> {
        Some("the driver cannot resume a process here".to_string())
    }
}

/// Where one engine is in its sleep family (the fix run fc item S1/L14):
/// Python holds `sleep_lock` across sleep, wake and close (P793, P812, P2196)
/// and the service holds its FIFO across a sleep (P788-805), so neither a new
/// request nor a second sleep/wake/close ever runs against a mid-sleep engine.
/// The workspace bans locks (plan §7), so this watch is the book: the request
/// side asks [`SuspendBook::accepts_requests`] and the sleep family waits its
/// way through [`SuspendBook::wait_settled`] instead of locking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SuspendState {
    /// Awake: requests may run (Python: not `asleep`, no `sleep_lock` holder).
    Awake,
    /// The SLEEP command has been claimed and its answer, the fits check and
    /// the driver's suspend are still ahead (P793-799).
    GoingToSleep,
    /// Asleep with its parked footprint (Python's `self.asleep`, P804).
    Asleep,
    /// The driver's resume has been claimed and the WAKE answer is outstanding
    /// (P817-822).
    Waking,
    /// The engine is being ended where it sleeps: an evict's or a close's bare
    /// kill is with the owner thread (Python's `discard` P691-702 and `close`
    /// P2196-2205 both kill inside `with self.sleep_lock:`, so the engine is
    /// never seen by a request while it dies - the fix run fe2 c NEW-1). No
    /// request runs over the frozen process and no second sleep, wake, evict or
    /// close interleaves with the kill.
    Ending,
}

impl SuspendState {
    /// Whether the sleep family is mid-operation: the states a second sleep,
    /// wake, evict or close must wait out (`Awake` and `Asleep` are stable).
    fn in_progress(self) -> bool {
        matches!(self, Self::GoingToSleep | Self::Waking | Self::Ending)
    }
}

/// What a wake that asks for the book may start (see [`SuspendBook::claim_wake`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum WakeClaim {
    /// The book was `Asleep` and is now `Waking`: the caller owns the wake.
    Claimed,
    /// The engine was `Awake`: a wake has nothing to do (Python: no resume,
    /// no WAKE, the lock never held).
    Awake,
    /// A sleep or wake is in progress: wait it out and ask again.
    InProgress,
}

/// What a sleep that asks for the book may start (see [`SuspendBook::claim_sleep`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SleepClaim {
    /// The book was `Awake` and is now `GoingToSleep`: the caller owns the sleep.
    Claimed,
    /// The engine already sleeps: Python's `Service.sleep` answers "asleep"
    /// without calling the engine (`serve/service.py` 884-889) - the caller
    /// sends NOTHING and the state stays `Asleep` (the fix run fc review,
    /// round 3).
    Asleep,
    /// A sleep or wake is in progress: wait it out and ask again.
    InProgress,
}

/// What one backend keeps for the sleep family: the injected driver and footprint
/// reader, the control commands' bound, whether the engine sleeps (and what the
/// park measured, Python's `self.parked`), the state of the sleep family
/// ([`SuspendState`], the fix run fc S1/L14) and the engine's `VRAM` figures as
/// Python's `self.info` keeps them.
pub(super) struct SuspendBook {
    /// The checkpoint driver: the default answers `available()` false (nothing
    /// sleeps here); the server installs the real `suspend_cuda` driver.
    pub(super) driver: Arc<dyn CheckpointDriver>,
    /// The per-card footprint reader the park measures with.
    pub(super) parked_reader: ParkedReader,
    /// The bound of one `VRAM`/`SLEEP`/`WAKE` answer (Python's `timeout = 120.0`).
    pub(super) ctl_s: Duration,
    /// Whether the engine sleeps, and what the park measured (P788-805).
    pub(super) asleep: watch::Sender<Option<Parked>>,
    /// Where the sleep family is (the fix run fc S1/L14, see [`SuspendState`]).
    state: watch::Sender<SuspendState>,
    /// The engine's `VRAM` figures, last line wins (P852-853).
    pub(super) figures: watch::Sender<BTreeMap<String, String>>,
    // Receivers held so the sends never fail. Held, never read.
    _seen_asleep: watch::Receiver<Option<Parked>>,
    _seen_state: watch::Receiver<SuspendState>,
    _seen_figures: watch::Receiver<BTreeMap<String, String>>,
}

impl Default for SuspendBook {
    fn default() -> Self {
        let (asleep, seen_asleep) = watch::channel(None);
        let (state, seen_state) = watch::channel(SuspendState::Awake);
        let (figures, seen_figures) = watch::channel(BTreeMap::new());
        Self {
            driver: Arc::new(NoCheckpointDriver),
            parked_reader: Arc::new(|_pid| Vec::new()),
            ctl_s: Duration::from_secs(crate::bounds::ENGINE_OP_S),
            asleep,
            state,
            figures,
            _seen_asleep: seen_asleep,
            _seen_state: seen_state,
            _seen_figures: seen_figures,
        }
    }
}

impl SuspendBook {
    /// The state as a copy: no watch borrow ever reaches an await.
    pub(super) fn state(&self) -> SuspendState {
        *self.state.borrow()
    }

    /// The state as a [`watch`] the session task reads: the request side asks the SAME state
    /// [`SuspendBook::claim_sleep`] sets, and it asks it where requests and control commands are
    /// taken in order (the fix run fe3 DS re-check b NEW-1). [`SuspendBook::accepts_requests`]
    /// answers early at the submit, but that ask and the claim are not one step, so the task
    /// asks again at the moment a core would start: Python's service holds its FIFO across the
    /// whole sleep and `ProcessEngine.sleep` runs inside one `sleep_lock` (`basalt @ 0db0a4faa,
    /// serve/engine/process.py` P788-805, P793), so no request is ever dispatched to an engine
    /// between its `SLEEP` and the driver's suspend.
    pub(super) fn watch_state(&self) -> watch::Receiver<SuspendState> {
        self.state.subscribe()
    }

    /// Clones of the book's two publishes, for a claim's hand-off to a
    /// blocking driver call (the claim guards' `FfiLanding`, CC1 fix 2
    /// MEDIUM 1): the hand-off lands the book through them when the async
    /// side cannot - clones, so the guard's own landing stays its own.
    pub(super) fn landing_handles(&self) -> (watch::Sender<SuspendState>, watch::Sender<Option<Parked>>) {
        (self.state.clone(), self.asleep.clone())
    }

    /// Whether the engine may take a NEW request: true only when `Awake` -
    /// never while a sleep is going in, while it sleeps, while a wake is in
    /// flight, or while the engine is being ended where it sleeps (`Ending`,
    /// the fix run fe2 c NEW-1) - Python: the FIFO and `sleep_lock` hold
    /// requests back across the whole sleep and across the kill of a sleeping
    /// engine, P788-805, P793, P812, P691-702, P2196). The request side
    /// (`session_wiring`) is meant to ask this before it lets a run start (the
    /// fix run fc S1/L14; that wiring is a later run's); inside the sleep family
    /// it is the `Awake` test of [`SuspendBook::claim_wake`].
    pub(crate) fn accepts_requests(&self) -> bool {
        self.state() == SuspendState::Awake
    }

    /// Claims a sleep: `Awake` -> `GoingToSleep`, atomically, BEFORE the SLEEP
    /// command is sent, so no new request opens behind it (S1). It NEVER claims
    /// from `Asleep` (the fix run fc review, round 3): a sleep of an asleep
    /// engine would send SLEEP to a frozen process. Python's `Service.sleep`
    /// answers "asleep" without calling the engine when it already sleeps
    /// (`serve/service.py` 884-889), and `ProcessEngine.sleep` only ever sets
    /// `asleep` on success (P804); an in-progress sleep or wake answers
    /// "wait and ask again" ([`SuspendBook::wait_settled`], never a lock).
    pub(super) fn claim_sleep(&self) -> SleepClaim {
        if self.state.send_if_modified(|state| {
            if *state == SuspendState::Awake {
                *state = SuspendState::GoingToSleep;
                return true;
            }
            false
        }) {
            SleepClaim::Claimed
        } else if self.state() == SuspendState::Asleep {
            SleepClaim::Asleep
        } else {
            SleepClaim::InProgress
        }
    }

    /// Claims a wake: `Asleep` -> `Waking`, atomically, before the driver's
    /// resume; the WAKE answer keeps `Waking` until it arrived (the fix run fc
    /// M8). `Awake` answers "nothing to wake"; the in-progress states answer
    /// "wait and ask again".
    pub(super) fn claim_wake(&self) -> WakeClaim {
        if self.state.send_if_modified(|state| {
            if *state == SuspendState::Asleep {
                *state = SuspendState::Waking;
                return true;
            }
            false
        }) {
            WakeClaim::Claimed
        } else if self.accepts_requests() {
            WakeClaim::Awake
        } else {
            WakeClaim::InProgress
        }
    }

    /// Claims an END: `Asleep` -> `Ending`, atomically, before the bare kill of
    /// the sleeping engine goes to the owner thread, so no request opens behind
    /// it and no second sleep, wake, evict or close interleaves with the kill
    /// (the fix run fe2 c NEW-1: Python kills inside `sleep_lock`, P691-702 and
    /// P2196-2205). `true` when this call claimed it; `Awake` (nothing sleeps,
    /// nothing to end) and the in-progress states answer `false` - the caller
    /// waits a claimed operation out and asks again ([`SuspendBook::wait_settled`]).
    pub(super) fn claim_end(&self) -> bool {
        self.state.send_if_modified(|state| {
            if *state == SuspendState::Asleep {
                *state = SuspendState::Ending;
                return true;
            }
            false
        })
    }

    /// The book in one landing state: where a claimed sleep, wake or end leaves
    /// it (`Awake`, `Asleep`). The claim guards of the `sleep_claim` module
    /// publish through this; `Awake` with the parked footprint cleared is
    /// [`SuspendBook::reset_for_spawn`] (the guard calls that one itself).
    pub(super) fn publish(&self, state: SuspendState) {
        self.state.send(state).ok();
    }

    /// The book of a fresh engine process: `asleep = False`, `parked = None`
    /// and the state awake - Python's `__init__` (P314-315), which every start
    /// re-runs (`restart() re-runs this`, P468). `start.rs` is meant to call
    /// this at every spawn (fix run fc S3/M6; that call is a later run's); the
    /// sleep family calls it wherever its process is gone or going - the book
    /// a close, an evict or an ended wake leaves behind is exactly the fresh
    /// book a new process starts with.
    pub(crate) fn reset_for_spawn(&self) {
        self.asleep.send(None).ok();
        self.state.send(SuspendState::Awake).ok();
    }

    /// Waits out an operation in progress (`GoingToSleep`, `Waking`, `Ending`) -
    /// the state is stable (`Awake` or `Asleep`) or the book is gone when this
    /// answers. The lock-free shape of "a second sleep, wake, evict or close
    /// never interleaves" (S1/L14, and the end claim of the fix run fe2 c NEW-1).
    ///
    /// The fix run fe2 c NEW-2: an operation whose future was dropped mid-await
    /// is not left here forever - the claim guard of the `sleep_claim` module
    /// lands the book on the way out, which is what makes this wait bounded.
    pub(super) async fn wait_settled(&self) {
        let mut seen = self.state.subscribe();
        loop {
            let busy = seen.borrow_and_update().in_progress();
            if !busy {
                return;
            }
            if seen.changed().await.is_err() {
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fix run fc item S3/M6: Python's `__init__` - re-run for every engine
    /// process (`restart() re-runs this`, P468) - resets `asleep`/`parked` at
    /// every start (P314-315), so a new process starts with an awake book.
    #[test]
    fn reset_for_spawn_leaves_the_awake_book_of_a_fresh_process() {
        let book = SuspendBook::default();
        assert!(book.accepts_requests(), "a fresh book is awake");
        book.asleep
            .send(Some(Parked {
                ram_mib: Some(10),
                footprint_mib: vec![(0, 900)],
            }))
            .ok();
        book.publish(SuspendState::Asleep);
        assert_eq!(book.state(), SuspendState::Asleep, "the book says it sleeps");
        assert!(!book.accepts_requests(), "a sleeping engine takes no request");
        book.reset_for_spawn();
        assert_eq!(book.state(), SuspendState::Awake, "a new process starts awake");
        assert!(book.accepts_requests(), "and takes requests");
        assert!(book.asleep.borrow().is_none(), "and remembers no parked footprint");
    }

    /// Fix run fe2 c NEW-1: an end is claimed out of `Asleep` only, and the
    /// `Ending` state it lands on keeps requests out (the kill of the frozen
    /// process is in flight) and waits a second sleep, wake or end out.
    #[test]
    fn claim_end_from_asleep_lands_ending_and_refuses_requests() {
        let book = SuspendBook::default();
        book.publish(SuspendState::Asleep);
        assert!(book.claim_end(), "an engine that sleeps can be ended where it sleeps");
        assert_eq!(book.state(), SuspendState::Ending, "the end is claimed");
        assert!(
            !book.accepts_requests(),
            "no request runs over the frozen process the kill is for"
        );
        assert_eq!(
            book.claim_sleep(),
            SleepClaim::InProgress,
            "a sleep waits the end out (never a second SLEEP to a frozen engine)"
        );
        assert_eq!(book.claim_wake(), WakeClaim::InProgress, "a wake waits the end out");
        assert!(!book.claim_end(), "a second evict/close waits the end out too");
        assert_eq!(book.state(), SuspendState::Ending, "and changes nothing");
    }

    /// Fix run fe2 c NEW-1: the states that are not `Asleep` never claim an end -
    /// a running engine has nothing to end (its caller runs `stop_engine` as
    /// ever), and a sleep or wake in progress is waited out first.
    #[test]
    fn claim_end_never_claims_from_awake_or_busy() {
        let book = SuspendBook::default();
        assert!(!book.claim_end(), "an awake engine has no sleep to end");
        assert_eq!(book.state(), SuspendState::Awake, "and stays awake");
        assert_eq!(book.claim_sleep(), SleepClaim::Claimed, "a sleep claims");
        assert!(!book.claim_end(), "an end never cuts in on a sleep");
        assert_eq!(book.state(), SuspendState::GoingToSleep, "and leaves it alone");
        book.publish(SuspendState::Asleep);
        assert_eq!(book.claim_wake(), WakeClaim::Claimed, "a wake claims");
        assert!(!book.claim_end(), "an end never cuts in on a wake");
        assert_eq!(book.state(), SuspendState::Waking, "and leaves it alone");
    }
}
