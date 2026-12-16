//! The park/sleep half of the [`BasaltBackend`] sleep family, split out of
//! [`sleep`](super::sleep) by the fix run fc (the 400-line rule): the SLEEP
//! command, the fits check asked with what the park measured once the cache is
//! down, and the driver's suspend (`basalt @ 0db0a4faa,
//! serve/engine/process.py` P788-805) - any refusal sends WAKE and leaves the
//! engine as it was.
//!
//! The S1/L14 shape of this half: the sleep is claimed on the [`sleep_book`]
//! state book BEFORE the SLEEP line goes out (so the request side stops opening
//! new runs behind it), the claim is cleared on every failure path, and a second
//! sleep, wake or close that arrives while one is in progress waits it out
//! through the watch - Python holds its FIFO and `sleep_lock` across the whole
//! sleep (P788-805, P793); locks are banned here (plan §7). The fix run fe2
//! c NEW-2 put the claim in a [`ClaimGuard`](super::sleep_claim::ClaimGuard), so
//! a sleep whose future is dropped mid-await cannot leave the book stuck: it
//! lands awake, and once the SLEEP is out the drop ends the engine (Python
//! retires an engine whose control command got no answer, P848, P863-865).

use std::sync::Arc;

use crate::backend::{ParkCheck, ParkOutcome, Parked};
use crate::basalt::suspend::CheckpointDriver;
use crate::outcome::{EngineError, EngineResult, ENGINE_ERROR_KIND};

use super::life::BasaltBackend;
use super::session_task::{CtlOutcome, NOT_SENT};
use super::sleep::refusal;
use super::sleep_book::{SleepClaim, SuspendState};
use super::sleep_claim::{self, ClaimGuard};
use super::state::RunState;

impl BasaltBackend {
    /// The body of [`Backend::park`] and [`Backend::sleep`] (`process.py` P788-805):
    /// the claim of the sleep state, the SLEEP command, the fits check asked with
    /// what the park measured once the cache is down, and the driver's suspend -
    /// any refusal sends WAKE and leaves the engine as it was.
    pub(super) async fn sleep_engine(&self, fits: ParkCheck, park: bool) -> EngineResult<ParkOutcome> {
        let op = if park { "park" } else { "sleep" };
        let driver = Arc::clone(&self.suspend.driver);
        // `available()` stays synchronous on purpose (CC1 review MEDIUM 2):
        // after the process-global init - which the server pays on a blocking
        // thread at boot (`suspend_cuda::warm`) - it is a cheap `OnceLock`
        // read, and hopping it would let a second sleep claim before the first
        // (the interleaving the sleep book encodes, `basalt_la4_fix_fc_sleep`).
        // A driver that never warmed pays its bounded one-time init here.
        if !driver.available() {
            return Err(EngineError::Unsupported(op));
        }
        let pid = match self.state() {
            RunState::Running { pid, .. } => pid,
            RunState::Down | RunState::Starting { .. } | RunState::Forked { .. } | RunState::Exited { .. } => {
                return Err(EngineError::Died {
                    note: NOT_SENT.to_string(),
                });
            }
        };
        // S1/L14: claim BEFORE the SLEEP goes out (no new request opens behind
        // it) and never interleave with a sleep or wake in progress: wait that
        // one out (the watch, never a lock) and claim then (P788-805, P793).
        // The engine that ALREADY sleeps sends nothing (review round 3):
        // Python's `Service.sleep` answers "asleep" without calling the engine
        // (`serve/service.py` 884-889) - a SLEEP would reach a frozen process.
        loop {
            match self.suspend.claim_sleep() {
                SleepClaim::Claimed => break,
                SleepClaim::Asleep => {
                    // The state stays `Asleep` and nothing touches the engine
                    // or the driver. The `Backend` trait has no "already
                    // asleep" outcome (`ParkOutcome`), so this answers the
                    // landed outcome of the current kind: the park's stored
                    // measurement, or Slept.
                    let stored = self.suspend.asleep.borrow().clone();
                    return Ok(match (park, stored) {
                        (true, Some(parked)) => ParkOutcome::Parked(parked),
                        _ => ParkOutcome::Slept,
                    });
                }
                SleepClaim::InProgress => self.suspend.wait_settled().await,
            }
        }
        // Claimed: `GoingToSleep`, and the [`ClaimGuard`] of the fix run fe2
        // c NEW-2 from here on: a future dropped mid-sleep (the router's op
        // timeout, a `CatchPanic`) lands the book awake again - or ends the
        // engine, once a control command is out - instead of leaving it
        // `GoingToSleep` forever, where every request answers `Asleep` and every
        // later sleep, wake, evict and close waits it out in vain.
        let mut guard = sleep_claim::claim(&self.suspend, SuspendState::Awake);
        let outcome = self.sleep_claimed(&mut guard, &driver, pid, fits, park).await;
        // Every answer but a landed sleep leaves the engine awake as it was:
        // Python's failure paths of P793-802 store no `asleep`, so the claim
        // clears on all of them - the Busy, the refusals, the deaths and the
        // WAKE that undoes a refused sleep. (The landed sleep settles the
        // claim inside `sleep_claimed`.) A claim whose landing handed off to
        // a blocking driver call (CC1 fix 2 MEDIUM 1) has settled itself -
        // the spent guard owes nothing here.
        if !guard.spent() && !matches!(outcome, Ok(ParkOutcome::Slept | ParkOutcome::Parked(_))) {
            guard.finish(SuspendState::Awake);
        }
        outcome
    }

    /// The claimed sleep's run: the SLEEP command over the idle control lines
    /// (the FIFO holds the requests back while it runs, P788-805), the fits
    /// check, and the driver's suspend. `guard` lands the sleep book on every
    /// way out of it.
    async fn sleep_claimed(
        &self,
        guard: &mut ClaimGuard<'_>,
        driver: &Arc<dyn CheckpointDriver>,
        pid: u32,
        fits: ParkCheck,
        park: bool,
    ) -> EngineResult<ParkOutcome> {
        // The half that touches the engine begins, so the guard is armed first:
        // a SLEEP whose answer is never read - because the future was dropped -
        // leaves the engine's state unknown, and Python retires such an engine
        // (`_vram_command` P848, P863-865).
        if let Some(tx) = self.commands() {
            let op = if park { "park" } else { "sleep" };
            guard.arm_end(tx, format!("the {op} was abandoned before the engine answered"));
        }
        match self.ctl("SLEEP".to_string()).await {
            // The FIFO holds the requests back while a sleep runs (P788-805).
            CtlOutcome::Busy => return Ok(ParkOutcome::Busy),
            // ValueError on SLEEP (P796): not asleep, the engine is as it was.
            CtlOutcome::Refused(why) => return Err(refusal(why)),
            CtlOutcome::Dead(note) => return Err(EngineError::Died { note }),
            CtlOutcome::Figures(figures) => self.note_figures(&figures),
        }
        // The footprint reader asks the machine (NVML), so it runs on a
        // blocking thread (CC1 review MEDIUM 2). A reader that could not run
        // is NOT an empty measurement: Python's `process_by_gpu` raising
        // propagates out of `sleep` - the engine stays cache-down and not
        // asleep (`serve/engine/process.py` P798-800) - so this propagates
        // too, and the claim settles awake through the sleep family's way
        // out; an empty footprint standing in for unknown would let the fits
        // check pass on a measurement nobody made.
        let reader = Arc::clone(&self.suspend.parked_reader);
        let footprint = match tokio::task::spawn_blocking(move || reader(pid)).await {
            Ok(footprint) => footprint,
            Err(err) => {
                return Err(EngineError::Failed {
                    status: None,
                    kind: ENGINE_ERROR_KIND.to_string(),
                    message: format!("the footprint reader could not run ({err})"),
                });
            }
        };
        let parked = Parked {
            ram_mib: self.held_mib(),
            footprint_mib: footprint,
        };
        if !fits(parked.clone()) {
            // Python's `ram_check()` answering why (P794-800): the VRAM goes back
            // and the sleep is refused with nothing changed.
            self.wake_back().await?;
            return Ok(ParkOutcome::Refused);
        }
        // The driver's suspend moves the engine's GPU state to host memory -
        // GBs, seconds on a big model - so it runs on a blocking thread (CC1
        // review MEDIUM 2), and the claim hands off (CC1 fix 2 MEDIUM 1):
        // the book cannot settle while the FFI is in flight - a dropped
        // future leaves it `GoingToSleep` and the blocking task lands it as
        // the abandoned claim would if the answer has no taker - so no wake,
        // close or second sleep can ever race the checkpoint.
        let (mut task_landing, mut landing) = guard.hand_off();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let suspending = Arc::clone(driver);
        tokio::task::spawn_blocking(move || {
            let why = suspending.suspend(pid);
            task_landing.answer(why, done_tx);
        });
        // The blocking task ended without answering (its FFI call is
        // panic-free by the workspace's denies): the claim lands as the
        // abandoned one would - the armed end fires, the engine ends
        // where it stands.
        let Ok(why) = done_rx.await else {
            landing.land_abandoned();
            return Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
        };
        if let Some(why) = why {
            // The driver refused: the WAKE undo runs as before (P799), and
            // the claim settles awake either way - the sleep family's way
            // out lands the spent guard's claim the same.
            let undone = self.wake_back().await;
            landing.settle(SuspendState::Awake);
            return match undone {
                Ok(()) => Err(refusal(why)),
                Err(wb) => Err(wb),
            };
        }
        self.set_asleep(Some(parked.clone()));
        landing.settle(SuspendState::Asleep);
        Ok(if park {
            ParkOutcome::Parked(parked)
        } else {
            ParkOutcome::Slept
        })
    }

    /// The WAKE that undoes a refused sleep (P799): Python's raising
    /// `_vram_command("WAKE")` fails the whole sleep when the engine does not come
    /// back awake, so neither may this.
    async fn wake_back(&self) -> EngineResult<()> {
        match self.ctl("WAKE".to_string()).await {
            CtlOutcome::Figures(figures) => {
                self.note_figures(&figures);
                Ok(())
            }
            CtlOutcome::Refused(why) => Err(refusal(why)),
            CtlOutcome::Dead(note) => Err(EngineError::Died { note }),
            CtlOutcome::Busy => Err(EngineError::Busy),
        }
    }
}
