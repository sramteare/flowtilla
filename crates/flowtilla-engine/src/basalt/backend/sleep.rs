//! The sleep family of [`BasaltBackend`] (R4, `logs/briefs/la4-r4-sleep.md`): the
//! `VRAM`/`SLEEP`/`WAKE` commands through the session task (which owns stdin and the
//! control lines, as Python's caller holds the FIFO and the control lines, P788-805),
//! the wake with the VRAM room check FIRST and the driver's resume (P807-827), and the
//! silent end of a wake whose GPU state cannot come back (P825-827). The park/sleep
//! half - the SLEEP command, the fits check and the driver's suspend - lives in
//! [`sleep_park`](super::sleep_park) (the fix run fc split it out under the 400-line
//! rule), and the two ends of a sleeping engine - `discard`'s kill where it sleeps
//! (P691-702) and `close`'s resume-then-kill (P2196-2205) with the close ladder - in
//! [`sleep_end`](super::sleep_end) (the fix run fe2 split them out under the same rule).
//! Every claim of the sleep book is guarded by [`ClaimGuard`](super::sleep_claim::ClaimGuard)
//! so an abandoned operation cannot strand the book (the fix run fe2 c NEW-2).
//!
//! The parked per-card footprint comes from the injected reader fn (integrator
//! decision 3: the engine crate may not read the hardware, so the wiring hands in
//! the hw reader); with none injected the footprint is empty, as `openai_child`
//! measures nothing either.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use crate::backend::Parked;
use crate::basalt::suspend::CheckpointDriver;
use crate::outcome::{EngineError, EngineResult, ShortCard, ENGINE_ERROR_KIND};

use super::life::BasaltBackend;
use super::session_task::{CtlOutcome, NOT_SENT};
use super::sleep_book::{ParkedReader, SuspendState, WakeClaim};
use super::sleep_claim::{self, FfiLanding};
use super::state::RunState;

impl BasaltBackend {
    /// The checkpoint driver of the sleep family; without one (the default) the
    /// engine cannot sleep, as `suspend.available()` answers false off Linux.
    #[must_use]
    pub fn with_driver(mut self, driver: Arc<dyn CheckpointDriver>) -> Self {
        self.suspend.driver = driver;
        self
    }

    /// The per-card footprint reader the park measures with (`process_by_gpu`).
    #[must_use]
    pub fn with_parked_reader(mut self, reader: ParkedReader) -> Self {
        self.suspend.parked_reader = reader;
        self
    }

    /// The bound of one `VRAM`/`SLEEP`/`WAKE` answer: `timeout = 120.0` in
    /// production (P780, P833), shrunk by a test.
    #[must_use]
    pub fn with_ctl_timeout(mut self, ctl_s: Duration) -> Self {
        self.suspend.ctl_s = ctl_s;
        self
    }

    /// The engine's info map as the `VRAM` lines update it (Python's `self.info`,
    /// P852-853): the `expert_slots`/`vram_free_mib` figures the line carried, and
    /// the whole last line under `vram`. The INFO facts of READY itself are the
    /// wiring's (they arrive with [`crate::backend::Ready`]).
    #[must_use]
    pub fn info(&self) -> BTreeMap<String, String> {
        self.suspend.figures.borrow().clone()
    }

    /// Whether the engine sleeps, and what the park measured (Python's
    /// `self.asleep`/`self.parked`).
    pub(super) fn asleep_state(&self) -> Option<Parked> {
        self.suspend.asleep.borrow().clone()
    }

    pub(super) fn set_asleep(&self, parked: Option<Parked>) {
        self.suspend.asleep.send(parked).ok();
    }

    /// The body of [`Backend::wake`] and [`Backend::wake_from_sleep`] (`process.py`
    /// P807-827): the claim of the wake, the VRAM room check FIRST (`WakeBlocked`,
    /// the engine untouched and still asleep), then the driver's resume, then the
    /// WAKE command. A resume or a WAKE that fails ends the engine: its GPU state
    /// cannot come back, so the next request must start a fresh one.
    /// `wake_from_sleep` has no free figures, so - as Python's default
    /// `vram_check=None` - its check asks nothing.
    pub(super) async fn wake_engine(&self, free_mib: Option<Vec<(u32, u64)>>) -> EngineResult<()> {
        // S1/L14: `Asleep` -> `Waking` claimed before the driver is touched; a
        // sleep or wake in progress is waited out, never interleaved with
        // (Python's `sleep_lock` across the whole wake, P812).
        loop {
            match self.suspend.claim_wake() {
                WakeClaim::Claimed => break,
                // Not asleep: nothing to wake (Python: no resume, no WAKE).
                WakeClaim::Awake => return Ok(()),
                WakeClaim::InProgress => self.suspend.wait_settled().await,
            }
        }
        // Claimed: `Waking`, and the [`ClaimGuard`] of the fix run fe2 c NEW-2
        // from here on - every way out lands the book through it, and a future
        // dropped mid-wake lands `Asleep` (or ends the engine, once a command is
        // out) instead of leaving it `Waking` forever.
        let mut guard = sleep_claim::claim(&self.suspend, SuspendState::Asleep);
        let footprint = self.asleep_state().map_or_else(Vec::new, |parked| parked.footprint_mib);
        let driver = Arc::clone(&self.suspend.driver);
        // `available()` stays synchronous on purpose (CC1 review MEDIUM 2):
        // after the process-global init - which the server pays on a blocking
        // thread at boot (`suspend_cuda::warm`) - it is a cheap `OnceLock`
        // read, and hopping it to a blocking thread would reorder the claim:
        // two concurrent sleepers can both leave for the pool and the second
        // can claim before the first - the interleaving the sleep book
        // encodes and `basalt_la4_fix_fc_sleep` pins (a wake that must wait
        // out an in-flight sleep). A driver that never warmed pays its
        // bounded one-time init here.
        if !driver.available() {
            guard.finish(SuspendState::Asleep);
            return Err(EngineError::Unsupported("wake"));
        }
        let pid = match self.state() {
            RunState::Running { pid, .. } => pid,
            RunState::Down | RunState::Starting { .. } | RunState::Forked { .. } | RunState::Exited { .. } => {
                // The sleeping process is gone: its GPU state is gone with it,
                // and the book is as fresh as a new process starts with.
                guard.finish(SuspendState::Awake);
                return Err(EngineError::Died {
                    note: NOT_SENT.to_string(),
                });
            }
        };
        // P812-814: `vram_check(self.parked)` first - the refusal never reaches the
        // driver, and the engine stays asleep.
        let short = free_mib.map_or_else(Vec::new, |free| short_cards(&footprint, &free));
        if !short.is_empty() {
            guard.finish(SuspendState::Asleep);
            return Err(EngineError::WakeBlocked { short });
        }
        // The half that touches the engine begins: the driver's resume is the
        // first thing an abandoned wake cannot undo, and the WAKE behind it is a
        // control command whose answer a dropped future never reads - which in
        // Python RETIRES the engine (P848, P863-865). So the guard is armed before
        // it: a wake dropped from here ends the engine (c NEW-2).
        if let Some(tx) = self.commands() {
            guard.arm_end(tx, "the wake was abandoned before the engine answered".to_string());
        }
        // The driver's resume puts the GPU state back - the blocking half of
        // the wake (CC1 review MEDIUM 2) - so it runs on a blocking thread,
        // and the claim hands off (CC1 fix 2 MEDIUM 1): the book stays
        // `Waking` until the FFI answers - a dropped future mid-call leaves
        // it so and the blocking task lands it as the abandoned claim would
        // if the answer has no taker - so no close or second wake can race
        // the restore, and a drop after the answer ends the engine as the
        // armed guard always did.
        let (mut task_landing, mut landing) = guard.hand_off();
        let (done_tx, done_rx) = tokio::sync::oneshot::channel();
        let resuming = Arc::clone(&driver);
        tokio::task::spawn_blocking(move || {
            let why = resuming.resume(pid);
            task_landing.answer(why, done_tx);
        });
        // The blocking task ended without answering (its FFI call is
        // panic-free by the workspace's denies): the claim lands as the
        // abandoned one would - the armed end fires, the engine ends
        // where it stands - and the caller gets `EngineDied`.
        let Ok(why) = done_rx.await else {
            landing.land_abandoned();
            return Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
        };
        if let Some(why) = why {
            // P816-827 and P2196-2205: the state cannot come back and a frozen
            // process would never answer QUIT - it ends where it sleeps, and the
            // caller gets `EngineDied`.
            return Err(self.wake_over(why, &mut landing).await);
        }
        // The book stays `Waking` across the WAKE (fix run fc M8): Python sends
        // it under `sleep_lock` with the FIFO held (P812, P819-822), so it is
        // never busy, and no retry may find this engine "awake" before the WAKE
        // has answered. Only its VRAM line may end the wake awake.
        match self.ctl("WAKE".to_string()).await {
            CtlOutcome::Figures(figures) => {
                self.note_figures(&figures);
                landing.settle(SuspendState::Awake);
                Ok(())
            }
            // Anything but the VRAM line - the refusal, the death, and the Busy
            // that cannot happen in Python - is its ValueError of P822-826: the
            // caches could not come back, so asleep is cleared, the engine goes
            // silent, and the answer is `EngineDied`.
            CtlOutcome::Refused(why) => Err(self.wake_over(why, &mut landing).await),
            CtlOutcome::Dead(note) => Err(self.wake_over(note, &mut landing).await),
            CtlOutcome::Busy => Err(self.wake_over(EngineError::Busy.to_string(), &mut landing).await),
        }
    }

    /// The body of [`Backend::vram`] (`process.py` P778-781 with `_vram_command`):
    /// the `VRAM <mib>` command and its figures; the refusal is the engine's own
    /// text, still alive.
    pub(super) async fn vram_engine(&self, reserve_mib: u64) -> EngineResult<()> {
        match self.ctl(format!("VRAM {reserve_mib}")).await {
            CtlOutcome::Figures(figures) => {
                self.note_figures(&figures);
                Ok(())
            }
            CtlOutcome::Refused(why) => Err(refusal(why)),
            CtlOutcome::Dead(note) => Err(EngineError::Died { note }),
            CtlOutcome::Busy => Err(EngineError::Busy),
        }
    }

    /// The close of a failed wake (fix run fc S6/M8), Python's P825-827: the
    /// silent note FIRST (P826 - stored before the kill, the R6 shape of
    /// `_mark_silent` + `_kill_silent`), then the bare KILL of the engine whose
    /// GPU state cannot come back (it could never answer QUIT, P2196-2205) - and
    /// `EngineDied` carrying the why.
    ///
    /// The hand-off's landing takes the guard's place (CC1 fix 2 MEDIUM 1):
    /// the book stays `Waking` while that kill runs - P812 holds `sleep_lock`
    /// across the whole branch, and Python's `asleep = False` (P825) is only
    /// ever seen by code the lock keeps out. So no request reaches the frozen
    /// process, `Ok` lands the fresh book of a gone process, and a kill that
    /// could not reap it goes back to `Asleep` - a retry then reaches the bare
    /// kill again, never a QUIT ladder over a frozen engine. A future dropped
    /// mid-kill fires the landing as the abandoned claim (the armed end: the
    /// engine ends where it stands), exactly as the guard did.
    async fn wake_over(&self, why: String, landing: &mut FfiLanding) -> EngineError {
        self.silent.send(Some(why.clone())).ok();
        let ended = self.end_asleep().await;
        landing.settle(if ended.is_ok() {
            SuspendState::Awake
        } else {
            SuspendState::Asleep
        });
        EngineError::Died { note: why }
    }

    /// One `VRAM`/`SLEEP`/`WAKE` through the session task (P833-865).
    pub(super) async fn ctl(&self, line: String) -> CtlOutcome {
        // `_vram_command`'s first line: `if not self.alive()` (P840).
        if !matches!(self.state(), RunState::Running { .. }) {
            return CtlOutcome::Dead("the engine is not running".to_string());
        }
        // The borrow ends with the statement: no watch borrow reaches the await.
        let Some(handle) = self.session.borrow().clone() else {
            return CtlOutcome::Dead(NOT_SENT.to_string());
        };
        let Ok(answer) = handle.ctl(line, self.suspend.ctl_s) else {
            return CtlOutcome::Dead(NOT_SENT.to_string());
        };
        // The task answers every command it took: a lost answer means it ended with
        // the engine - Python's EOF, `EngineDied("the engine ended")`.
        answer
            .await
            .unwrap_or_else(|_| CtlOutcome::Dead("the engine ended".to_string()))
    }

    /// `self.info.update(...)` and `self.info["vram"] = out`
    /// (`basalt @ 0db0a4faa serve/engine/process.py` 855-861): the answer joins the
    /// INFO map through [`crate::basalt::metrics_agg::InfoWords::note_vram`] - the figures with the int rule, the
    /// whole answer under `vram` - and the sleep family's own flat record of the last
    /// answer (TM8's `info()` readers) keeps its string form.
    pub(super) fn note_figures(&self, figures: &[(String, String)]) {
        self.tm9.info.send_modify(|info| info.note_vram(figures));
        let joined = figures
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ");
        self.suspend.figures.send_modify(|info| {
            for key in ["expert_slots", "vram_free_mib"] {
                if let Some((_, value)) = figures.iter().find(|(k, _)| k == key) {
                    info.insert(key.to_string(), value.clone());
                }
            }
            info.insert("vram".to_string(), joined.clone());
        });
    }
}

/// Python's `Service._wake_vram_check` books, from the parked footprint and the
/// free MiB the wake may use: every card whose need passes its free is short,
/// and a card the free list does not name books 0 MiB free - short too. That
/// is an INTENTIONAL DIVERGENCE from `basalt @ 0db0a4faa, serve/service.py`
/// 853-855, kept by the integrator's decision (the fix run fc review, round
/// 2): there a `vram.free_mib` that answers `None` is not short, while here
/// refusing a wake beats risking an OOM and the `Backend` trait's free list
/// carries no "unknown free" value. The holders are the wiring's to add
/// (`vram.holders`); the engine crate cannot name them.
fn short_cards(parked: &[(u32, u64)], free: &[(u32, u64)]) -> Vec<ShortCard> {
    parked
        .iter()
        .filter_map(|(card, need)| {
            let free_mib = free
                .iter()
                .find(|(free_card, _)| free_card == card)
                .map_or(0, |(_, free_mib)| *free_mib);
            (*need > free_mib).then(|| ShortCard {
                card: *card,
                need_mib: *need,
                free_mib,
                holders: Vec::new(),
            })
        })
        .collect()
}

/// The engine's `ValueError` of a refused control command, alive as it stands:
/// `EngineError::Failed` carries its text (a `Died` is only for the process ending).
pub(super) fn refusal(why: String) -> EngineError {
    EngineError::Failed {
        status: None,
        kind: ENGINE_ERROR_KIND.to_string(),
        message: why,
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::Backend;

    use super::BasaltBackend;

    /// `BasaltBackend` must be usable through `&self` everywhere the
    /// `Backend` trait needs it: the shared state is watch + atomics only.
    #[test]
    fn the_backend_is_send_and_sync() {
        fn assert_backend<B: Backend>() {}
        assert_backend::<BasaltBackend>();
    }
}
