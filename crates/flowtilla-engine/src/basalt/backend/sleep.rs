//! The sleep family of [`BasaltBackend`] (R4, `logs/briefs/la4-r4-sleep.md`): the
//! `VRAM`/`SLEEP`/`WAKE` commands through the session task (which owns stdin and the
//! control lines, as Python's caller holds the FIFO and the control lines, P788-805),
//! the wake with the VRAM room check FIRST and the driver's resume (P807-827), and
//! the two ends of a sleeping engine: `discard` kills it where it sleeps (P691-702)
//! while `close` resumes it first and kills it when the resume fails (P2196-2205).
//! The park/sleep half - the SLEEP command, the fits check and the driver's
//! suspend - lives in [`sleep_park`](super::sleep_park) (the fix run fc split it
//! out under the 400-line rule).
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
use crate::outcome::{EngineError, EngineResult, ShortCard};
use crate::process::stop::StopBounds;

use super::conv::ConvFigures;
use super::life::BasaltBackend;
use super::owner_send;
use super::session_task::{CtlOutcome, NOT_SENT};
use super::sleep_book::{ParkedReader, SuspendState, WakeClaim};
use super::state::{whole_secs, RunState};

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
        // Claimed: `Waking`. Every way out lands either back on `Asleep`
        // (nothing was touched) or on `Awake` (woke, or the engine ends).
        let footprint = self.asleep_state().map_or_else(Vec::new, |parked| parked.footprint_mib);
        let driver = Arc::clone(&self.suspend.driver);
        if !driver.available() {
            self.suspend.to_asleep();
            return Err(EngineError::Unsupported("wake"));
        }
        let pid = match self.state() {
            RunState::Running { pid, .. } => pid,
            RunState::Down | RunState::Starting { .. } | RunState::Exited { .. } => {
                // The sleeping process is gone: its GPU state is gone with it,
                // and the book is as fresh as a new process starts with.
                self.suspend.reset_for_spawn();
                return Err(EngineError::Died {
                    note: NOT_SENT.to_string(),
                });
            }
        };
        // P812-814: `vram_check(self.parked)` first - the refusal never reaches the
        // driver, and the engine stays asleep.
        let short = free_mib.map_or_else(Vec::new, |free| short_cards(&footprint, &free));
        if !short.is_empty() {
            self.suspend.to_asleep();
            return Err(EngineError::WakeBlocked { short });
        }
        if let Some(why) = driver.resume(pid) {
            // P816-827 and P2196-2205: the state cannot come back and a frozen
            // process would never answer QUIT - it ends where it sleeps, and the
            // caller gets `EngineDied`.
            return Err(self.wake_over(why).await);
        }
        // The book stays `Waking` across the WAKE (fix run fc M8): Python sends
        // it under `sleep_lock` with the FIFO held (P812, P819-822), so it is
        // never busy, and no retry may find this engine "awake" before the WAKE
        // has answered. Only its VRAM line may end the wake awake.
        match self.ctl("WAKE".to_string()).await {
            CtlOutcome::Figures(figures) => {
                self.note_figures(&figures);
                self.suspend.reset_for_spawn();
                Ok(())
            }
            // Anything but the VRAM line - the refusal, the death, and the Busy
            // that cannot happen in Python - is its ValueError of P822-826: the
            // caches could not come back, so asleep is cleared, the engine goes
            // silent, and the answer is `EngineDied`.
            CtlOutcome::Refused(why) => Err(self.wake_over(why).await),
            CtlOutcome::Dead(note) => Err(self.wake_over(note).await),
            CtlOutcome::Busy => Err(self.wake_over(EngineError::Busy.to_string()).await),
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

    /// The body of [`Backend::evict`] here: an engine that sleeps is killed where it
    /// sleeps (Python's `discard`, P691-702 - the VRAM it left is another model's
    /// now, and its RAM-only conversations are lost), and then unloaded as ever.
    pub(super) async fn evict_engine(&self) -> EngineResult<()> {
        // A sleep or wake in progress ends first (Python's `with self.sleep_lock:`,
        // P691-702 as much as P2196).
        self.suspend.wait_settled().await;
        if self.suspend.state() == SuspendState::Asleep {
            self.suspend.reset_for_spawn();
            self.end_asleep().await?;
        }
        self.stop_engine().await
    }

    /// The body of [`Backend::unload`]: Python's `close` (P2192-2240) resumes a
    /// sleeping engine first - QUIT runs CUDA calls - and kills it where it sleeps
    /// when the resume fails (P2196-2205: it cannot run, so QUIT would never be
    /// answered).
    pub(super) async fn close_engine(&self) -> EngineResult<()> {
        // A sleep in progress ends first (Python's `with self.sleep_lock:`, P2196).
        self.suspend.wait_settled().await;
        if self.suspend.state() == SuspendState::Asleep {
            self.suspend.reset_for_spawn();
            if self.resume_before_quit().is_some() {
                self.end_asleep().await?;
            }
        }
        self.stop_engine().await
    }

    /// The `close` resume of a sleeping engine: `None` once its GPU state is back.
    fn resume_before_quit(&self) -> Option<String> {
        let pid = match self.state() {
            RunState::Running { pid, .. } => pid,
            RunState::Down | RunState::Starting { .. } | RunState::Exited { .. } => return None,
        };
        self.suspend.driver.resume(pid)
    }

    /// The close of a failed wake (fix run fc S6/M8), Python's P825-827:
    /// `asleep = False` FIRST (the retry must find "nothing to wake", never an
    /// engine believed asleep), then the silent note (P826 - stored before the
    /// kill, the R6 shape of `_mark_silent` + `_kill_silent`), then the bare
    /// KILL of the engine whose GPU state cannot come back (it could never
    /// answer QUIT, P2196-2205) - and `EngineDied` carrying the why.
    async fn wake_over(&self, why: String) -> EngineError {
        self.suspend.reset_for_spawn();
        self.silent.send(Some(why.clone())).ok();
        let _ = self.end_asleep().await;
        EngineError::Died { note: why }
    }

    /// Ends a frozen engine where it sleeps with the BARE KILL: no QUIT (it could
    /// never read it), no TERM (it could never run one, and a TERM left pending
    /// would kill whatever it wakes into) - Python's `proc.kill()`, `proc.wait(20)`
    /// of `discard` (P691-702) and `_kill_silent` (P2177-2179).
    ///
    /// The call order makes the follow-up close safe for the reaped pid: this
    /// answers only AFTER the owner thread published `Exited` (`stop_owned`
    /// sends the state before it answers the oneshot, `owner.rs`), so the
    /// close ladder that [`Backend::evict`] and [`Backend::unload`] run next
    /// (through `stop_engine`) sees `Exited` and returns `Ok(())` at once
    /// without ever sending the close command: no QUIT/TERM ladder runs for
    /// a pid this KILL reaped. A `Stuck` kill answers `Err` and the ladder is not
    /// reached. The fire-and-forget silent kill (`owner_send::kill_silent`,
    /// R6) has the same order: it publishes `Exited` on the owner thread too,
    /// and any later `unload` is a `stop_engine` over that state.
    async fn end_asleep(&self) -> EngineResult<()> {
        let Some(tx) = self.commands() else {
            return Ok(());
        };
        let kill_s = (*self.stop.borrow()).map_or_else(|| StopBounds::from_bounds().kill, |bounds| bounds.kill);
        let outcome = owner_send::request_kill(&tx, kill_s).await;
        owner_send::end_outcome_to_result(outcome, whole_secs(kill_s))
    }

    /// The close ladder both [`Backend::unload`] and [`Backend::evict`] end the
    /// process with, once the sleep book has said its piece (R4). A child never
    /// started or already ended is a success for both: nothing is left to release.
    pub(super) async fn stop_engine(&self) -> EngineResult<()> {
        match self.state() {
            RunState::Running { .. } | RunState::Starting { .. } => {}
            RunState::Down => return Ok(()),
            // The process was there and is gone: Python's close skips the ladder
            // but still reaches the figures' reset in its `finally` (P2224, P2240).
            RunState::Exited { .. } => {
                self.conv_figures.send_modify(ConvFigures::clear);
                return Ok(());
            }
        }
        let Some(tx) = self.commands() else {
            // The claim has not reached a spawn yet: nothing to stop (Python's
            // `close` with `proc is None` returns without the reset, P2194-2195).
            return Ok(());
        };
        let stop_bounds = (*self.stop.borrow()).unwrap_or_else(StopBounds::from_bounds);
        let ladder = stop_bounds.quit.unwrap_or(Duration::ZERO) + stop_bounds.term + stop_bounds.kill;
        let outcome = match owner_send::request_stop(&tx, stop_bounds).await {
            None => {
                // The owner thread is gone (it stops its child on its way
                // out) or never answered: (F) an outcome that stayed
                // unknown is a timeout, never a silent Ok.
                if matches!(self.state(), RunState::Running { .. } | RunState::Starting { .. }) {
                    Err(EngineError::TimedOut {
                        op: "unload",
                        after_s: whole_secs(ladder),
                    })
                } else {
                    Ok(())
                }
            }
            outcome => owner_send::end_outcome_to_result(outcome, whole_secs(ladder)),
        };
        // P2240 (R5a, the fix run fc L13): the close ends with `conversation = {}`
        // and `conversation_totals = None` - but only when the process ended:
        // Python's `finally` clears under `if self.proc is not None and
        // self.proc.poll() is not None` (P2224), so a `Stuck` or a timed-out
        // ladder that left the engine running keeps its figures for the retry.
        // `send_modify` answers in place, so nothing is held across an await.
        if outcome.is_ok() {
            self.conv_figures.send_modify(ConvFigures::clear);
        }
        outcome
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

    /// `self.info.update(...)` and `self.info["vram"] = out` (P852-853): the two
    /// figures the `VRAM` line carries join the info map, and the whole line goes
    /// under `vram` - the Python's nested dict, flattened here.
    pub(super) fn note_figures(&self, figures: &[(String, String)]) {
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
        kind: "engine_error".to_string(),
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
