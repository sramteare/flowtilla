//! The two ends of a sleeping [`BasaltBackend`] engine, split out of
//! [`sleep`](super::sleep) by the fix run fe2 (the 400-line rule): `evict` kills it
//! where it sleeps - Python's `discard` (`basalt @ 0db0a4faa, serve/engine/process.py`
//! P691-702: the VRAM it left is another model's now, and its RAM-only conversations
//! are lost) - while `close` resumes it first and kills it where it sleeps when the
//! resume fails (P2196-2205: it cannot run, so QUIT would never be answered), and then
//! runs the close ladder (P2192-2240) either way.
//!
//! Both ends claim the sleep book first (the fix run fe2 c NEW-1): Python runs the
//! kill INSIDE `with self.sleep_lock:` (P694, P2196), so a request never finds the
//! engine while its frozen process dies. `Awake` may only be published once the
//! process is gone (or proven to run again), which is what the `Ending` state of
//! [`SuspendBook::claim_end`] holds, and the [`ClaimGuard`] of the claim lands the book
//! even when this future is dropped mid-kill (c NEW-2).

use std::sync::Arc;
use std::time::Duration;

use crate::outcome::{EngineError, EngineResult};
use crate::process::stop::StopBounds;

use super::conv::ConvFigures;
use super::life::BasaltBackend;
use super::owner_send;
use super::sleep_book::SuspendState;
use super::sleep_claim::{self, ClaimGuard};
use super::state::{whole_secs, RunState};

impl BasaltBackend {
    /// The body of [`Backend::evict`] here: an engine that sleeps is killed where it
    /// sleeps (Python's `discard`, P691-702) and then unloaded as ever.
    pub(super) async fn evict_engine(&self) -> EngineResult<()> {
        let Some(mut end) = self.claim_end().await else {
            // Nothing sleeps: the ordinary ladder (Python's `unload` after the
            // `discard` guard found `asleep` false, P702).
            return self.stop_engine().await;
        };
        match self.end_asleep().await {
            // The process is gone: only now does the book become the fresh one a
            // new process starts with.
            Ok(()) => {
                end.finish(SuspendState::Awake);
                self.stop_engine().await
            }
            // The bare kill did not reap it: the book goes back to `Asleep` so a
            // retry ends it with the bare kill again, never with the QUIT ladder
            // of a frozen process.
            Err(e) => {
                end.finish(SuspendState::Asleep);
                Err(e)
            }
        }
    }

    /// The body of [`Backend::unload`]: Python's `close` (P2192-2240) resumes a
    /// sleeping engine first - QUIT runs CUDA calls - and kills it where it sleeps
    /// when the resume fails (P2196-2205: it cannot run, so QUIT would never be
    /// answered).
    pub(super) async fn close_engine(&self) -> EngineResult<()> {
        let Some(mut end) = self.claim_end().await else {
            return self.stop_engine().await;
        };
        let Some(pid) = self.running_pid() else {
            // The engine does not run: nothing resumed, nothing frozen - the
            // ladder runs with the claim intact, landing `Awake` either way.
            end.set_landing(SuspendState::Awake);
            let stopped = self.stop_engine().await;
            end.finish(SuspendState::Awake);
            return stopped;
        };
        // The close resume runs on a blocking thread (CC1 review MEDIUM 2)
        // with the claim's landing handed off (CC1 fix 2 MEDIUM 1/2): the
        // book stays `Ending` until the FFI answers - a close dropped
        // mid-call cannot race a second resume - and the task that ends
        // without answering is the refused-resume ending: the engine is
        // ended where it sleeps.
        let (task_landing, mut landing) = end.hand_off();
        let driver = Arc::clone(&self.suspend.driver);
        let answer = sleep_claim::blocking_call(task_landing, move || driver.resume(pid)).await;
        let why = match answer {
            Ok(why) => why,
            // The join-error arm: the task ended without answering - the
            // refused-resume ending (the engine is ended where it sleeps,
            // and this copy of the landing settles it). Close's outcome
            // carries no error text, so the join's reason - internal, never
            // the engine's refusal text - is only marked here: the `Some`
            // says the resume cannot run, and this path never reads the
            // string.
            Err(note) => Some(note),
        };
        if why.is_none() {
            // The process runs again unfrozen: the ladder runs with the book
            // still `Ending` (no request opens on an engine that is being
            // closed) and the landing is `Awake` either way - the process
            // ended, or it runs and is no longer frozen. A close dropped
            // mid-ladder therefore leaves a working engine, never one
            // believed asleep.
            landing.set_landing(SuspendState::Awake);
            let stopped = self.stop_engine().await;
            landing.settle(SuspendState::Awake);
            return stopped;
        }
        // It cannot run, so QUIT would never be answered (P2196-2205): end it
        // where it sleeps, as the evict does, and let the ladder follow the
        // end.
        match self.end_asleep().await {
            Ok(()) => {
                landing.settle(SuspendState::Awake);
                self.stop_engine().await
            }
            Err(e) => {
                landing.settle(SuspendState::Asleep);
                Err(e)
            }
        }
    }

    /// The pid of a running engine - the close resume's subject; `None` where
    /// the engine does not run (nothing to resume, nothing frozen).
    fn running_pid(&self) -> Option<u32> {
        match self.state() {
            RunState::Running { pid, .. } => Some(pid),
            RunState::Down | RunState::Starting { .. } | RunState::Forked { .. } | RunState::Exited { .. } => None,
        }
    }

    /// Claims the end of a sleeping engine (the fix run fe2 c NEW-1): a sleep, wake
    /// or end in progress is waited out first - Python's `with self.sleep_lock:` of
    /// `discard` (P694) and `close` (P2196) - and `Asleep` is then claimed as
    /// `Ending`. `None` when the engine turned out to run: nothing sleeps, so the
    /// caller's ladder is the ordinary one. A claim that loses a race to a wake or
    /// another end waits that one out and looks again.
    async fn claim_end(&self) -> Option<ClaimGuard<'_>> {
        loop {
            self.suspend.wait_settled().await;
            if self.suspend.accepts_requests() {
                return None;
            }
            if self.suspend.claim_end() {
                return Some(sleep_claim::claim(&self.suspend, SuspendState::Asleep));
            }
        }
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
    pub(super) async fn end_asleep(&self) -> EngineResult<()> {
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
            RunState::Running { .. } | RunState::Forked { .. } | RunState::Starting { .. } => {}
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
                // A forked engine not yet READY is a process too (LA4-FA2b).
                if matches!(
                    self.state(),
                    RunState::Running { .. } | RunState::Starting { .. } | RunState::Forked { .. }
                ) {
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
}
