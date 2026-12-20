//! The verdicts of a failed READY handshake, split out of [`start`](super::start):
//! the words the refused start says and the end of the child it forked.
//!
//! Python: the failed-start branch of `ProcessEngine.__init__`'s READY loop
//! (`basalt @ 0db0a4faa, serve/engine/process.py` P406-435) - the one
//! `max_context <= 0` branch answers a timeout, a death and a `READY 0` the
//! same way: end the child (P410-427), read the words from the engine log
//! (P431-434), append the unparsed lines before them (P502-503, deferred by
//! this port - the handshake thread holds no log path, see [`startfail`]).

use crate::outcome::EngineError;

use super::life::BasaltBackend;
use super::owner::startfail;
use super::owner_send::{self as send, StopOnDrop};
use super::ready::HandshakeFail;
use super::state::{whole_secs, Bounds, RunState};

impl BasaltBackend {
    /// A `READY` with no usable context is Python's failed start - the one
    /// `max_context <= 0` branch of P409-435: the child that reported it is
    /// ended on the stop ladder, and the start fails with the words that
    /// branch reads from the log (P431-434: the distinct error lines, else
    /// the last meaningful line, else the default, plus the hint). No
    /// trailing stdout `ERR` can stand behind it: the engine was answering,
    /// so `start_error_text` gets no fallback.
    pub(super) async fn zero_ready_failure(&self, guard: &mut StopOnDrop, bounds: Bounds) -> EngineError {
        guard.armed = false;
        let _ = send::request_stop(&guard.tx, bounds.stop()).await;
        EngineError::Start(startfail::start_error_text(&self.log_path(), None))
    }

    /// The handshake failure mapped onto the start's verdict, the child's
    /// end taken along the way (Python's P406-431). Every failure first
    /// appends the unparsed stdout lines the handshake collected (the
    /// deferred `_ready_pump` half of P502-503, which holds no log path),
    /// so the engine's own words stand in the log when the start's words
    /// are read back from it (P431-435).
    pub(super) async fn start_failure(
        &self,
        fail: HandshakeFail,
        guard: &mut StopOnDrop,
        bounds: Bounds,
    ) -> EngineError {
        match fail {
            HandshakeFail::TimedOut { unparsed } => {
                startfail::flush_unparsed(&self.log_path(), &unparsed);
                // Python's kill branch (P406-412): end it so the turn is
                // not held; the ladder's own answer does not change the
                // start's verdict.
                guard.armed = false;
                let _ = send::request_stop(&guard.tx, bounds.stop()).await;
                EngineError::TimedOut {
                    op: "start",
                    after_s: whole_secs(bounds.ready_s),
                }
            }
            HandshakeFail::Died { reason, unparsed } => {
                startfail::flush_unparsed(&self.log_path(), &unparsed);
                // Python's failure branch (P425-435): the reason comes from
                // the log - the distinct error lines, else the last
                // meaningful line, else the default - plus the hint; the
                // trailing stdout `ERR` stays only as the port's fallback
                // before the default.
                //
                // B6: the child's end is settled HERE, before the failure is
                // answered, so a retry's claim under a fresh generation never
                // meets a `Forked`/`Starting` state the stop is still running
                // on - the `EngineError::Start("already starting")` a retry
                // died on. If the owner already published `Exited` the child
                // is gone and there is nothing to stop; otherwise the bounded
                // ladder ends the child (dead: its reap answers at once, alive
                // but silent: QUIT/TERM/KILL) and publishes `Exited` before the
                // start returns Err, the way the `TimedOut` branch and
                // [`zero_ready_failure`] already do, and the way Python's
                // `restart` closes the previous engine before it retries.
                if matches!(self.state(), RunState::Exited { .. }) {
                    guard.armed = false;
                } else {
                    guard.armed = false;
                    let _ = send::request_stop(&guard.tx, bounds.stop()).await;
                }
                EngineError::Start(startfail::start_error_text(&self.log_path(), reason.as_deref()))
            }
            HandshakeFail::NoContext { unparsed } => {
                startfail::flush_unparsed(&self.log_path(), &unparsed);
                // B6: the engine answered READY, so the child is still up; end
                // it on the bounded ladder before the failure is answered, so a
                // retry's claim never meets a `Forked`/`Starting` state the
                // asynchronous stop has not finished with.
                guard.armed = false;
                let _ = send::request_stop(&guard.tx, bounds.stop()).await;
                EngineError::Start("the engine reported READY with no usable context".to_string())
            }
            HandshakeFail::NoPipe { unparsed } => {
                startfail::flush_unparsed(&self.log_path(), &unparsed);
                // B6: as `NoContext` - the pump died after READY, the child may
                // still run; settle it on the bounded ladder before answering.
                guard.armed = false;
                let _ = send::request_stop(&guard.tx, bounds.stop()).await;
                EngineError::Start("the READY reader ended before it handed the engine's output back".to_string())
            }
            HandshakeFail::VersionGate { message, unparsed } => {
                // A refused start leaves no live engine: clear its (never
                // set, but the previous engine's may still hold) profile.
                self.wire_profile.send(None).ok();
                startfail::flush_unparsed(&self.log_path(), &unparsed);
                // B6: as `NoContext` - the engine answered READY, so the child is
                // still up; the gate's refusal ends it on the bounded ladder
                // before the start is refused, and the refusal's words are the
                // gate's own.
                guard.armed = false;
                let _ = send::request_stop(&guard.tx, bounds.stop()).await;
                EngineError::Start(message)
            }
        }
    }
}
