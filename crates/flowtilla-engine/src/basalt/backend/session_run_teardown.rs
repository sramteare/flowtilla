//! The session task's exit (the 400-line rule split of [`session_run`](super::session_run)):
//! when the loop stops, whatever still waits - a live core, a queued solo request, a request
//! still buffered on the request channel - was never answered by a live engine, so each ends
//! with the not-sent `EngineDied` (basalt @ 0db0a4faa, serve/engine/process.py P2020,2024:
//! a `generate` that runs once the engine is not alive raises `"the engine is unavailable;
//! this request was not sent"`). A stream the task drops silent would leave its consumer
//! waiting for a terminal event that never comes.

use tokio::sync::mpsc;

use crate::generate::GenRequest;
use crate::outcome::EngineError;

use super::session_run::{unlink_resolved, Bound, Task};
use super::session_task::{not_sent_prompt_len, CtlOutcome, EncodeOutcome, SessionJob, SideOutcome, NOT_SENT};

impl Task {
    /// The loop's exit over a closed engine (the `events` channel ended, or its request
    /// channel closed while the lines were already over): end every live core, drain the
    /// request channel and the solo queue, all with the not-sent `Died`.
    pub(super) fn abandon(&mut self, requests: &mut mpsc::UnboundedReceiver<SessionJob>) {
        self.end_queued();
        Self::drain_requests(requests);
    }

    /// TM9: the figures a NOT-SENT ending adds - a request the engine took and refused
    /// before a core ran. They belong ONLY where Python had already set `busy`
    /// (`basalt @ 0db0a4faa serve/service.py` 1852) AND passed `ensure_loaded` (1868-1884):
    /// there the `finally` (2282-2309) adds them for this ending too - the whole prompt
    /// (`prompt_tokens_seen(len(ids), last)` over `last = {}` - no DONE arrived,
    /// 2286-2288) and nothing written. No core ran, so no live count moved: only the
    /// figures. The generation guard is the one `note_ending` runs (Python's
    /// `if self.proc is proc`, process.py 525): an ending that lands after a respawn
    /// adds nothing to the new process's figures.
    pub(super) fn note_not_sent(&self, request: &GenRequest) {
        let Some(metrics) = self.tm9.metrics_for(self.generation) else {
            return;
        };
        // No DONE arrived (`last = {}`, service.py 2286-2288), so no cache hits either.
        metrics.note_figures(u64::from(not_sent_prompt_len(request)), 0, 0);
    }

    /// The queued solo requests and any live core left at the loop's exit get the not-sent
    /// `Died` (the `None` the pump `finally` puts in every queue, P574-583, is Python's
    /// "the engine is gone"; the solo `Died` of `_take_control`'s `alive()` raise, P1355-1357).
    pub(super) fn end_queued(&mut self) {
        self.ctl_closed = true;
        for id in self.live() {
            self.end_core(id);
        }
        // MV1b slice 6: a media request parked while its sources were read or
        // encoded never reached a core - Python's `prepare` failing over a
        // dead engine ends the request before the run (service.py 1481-1485's
        // unlink covers the file); the pipeline's own answer finds no place
        // for itself and unlinks what it made. No figures: the request never
        // ran, as the solo queue's ending adds none.
        while let Some((_, parked)) = self.media_pending.pop() {
            parked.producer.error(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
            parked.producer.end();
        }
        while let Some(request) = self.solo_q.pop_front() {
            // TM9: no figures - Python's fifo waiter (`basalt @ 0db0a4faa
            // serve/service.py` 1826) has no `busy` yet (1852 comes after it), so the
            // `finally` (2282-2309) has nothing to add; a failed restart clears busy
            // (1882-1884). `rust_differs`: Python serves this request after a restart -
            // this port ends the task and refuses it with the not-sent `Died`.
            // Fix 1: a queued resolved media request's combined file goes with
            // it - no core ever takes it (service.py 1481-1485's unlink).
            unlink_resolved(request.embeddings.as_ref());
            request.producer.error(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
            request.producer.end();
        }
        // MV1b slice 5: an encode job the task took but never sent owes its
        // caller the death - the engine is gone, and the waiters never reach a
        // pipe that would answer them. (The EOF route normally answers them
        // first - `enc_eof` on the replies' `Closed` - this is the guard for
        // every exit that is not.)
        self.enc_eof();
        self.side_eof();
    }

    /// Close and drain the request channel: a `SessionJob::Request` that was submitted but
    /// never reached a core was not sent (P2020,2024); the slot-table reads and control commands
    /// answer their own receivers and are dropped with the task. An associated function: the
    /// drain ends the buffered requests and adds NOTHING to the task's figures - the request
    /// never reached the task, Python's fifo waiter (`basalt @ 0db0a4faa serve/service.py`
    /// 1826) has no `busy` yet (1852 comes after it; a failed restart clears busy,
    /// 1882-1884), so the `finally` (2282-2309) has nothing to add.
    pub(super) fn drain_requests(requests: &mut mpsc::UnboundedReceiver<SessionJob>) {
        requests.close();
        while let Ok(job) = requests.try_recv() {
            match job {
                SessionJob::Request(request) => {
                    // TM9: no figures - the request never reached the task: Python's fifo
                    // waiter (`basalt @ 0db0a4faa serve/service.py` 1826) has no `busy` yet
                    // (1852 comes after it; a failed restart clears busy, 1882-1884), so the
                    // `finally` (2282-2309) has nothing to add.
                    // Fix 1: a resolved media request buffered on the channel owes
                    // its combined file the same unlink - no core ever takes it.
                    unlink_resolved(request.embeddings.as_ref());
                    request.producer.error(EngineError::Died {
                        note: NOT_SENT.to_string(),
                    });
                    request.producer.end();
                }
                // MV1b slice 5: an encode job that never reached the task owes
                // its caller the death too - the receiver learns the engine is
                // gone instead of waiting on a task that ended.
                SessionJob::Encode(command) => {
                    let _ = command.reply.send(EncodeOutcome::Dead(NOT_SENT.to_string()));
                }
                SessionJob::Side(command) => {
                    let _ = command.reply.send(SideOutcome::Dead("the engine ended".to_string()));
                }
                // Fix 1: the command's death wears the shape the task's own
                // alive check answers (`ctl_take`: "the engine is not
                // running") - the NOT_SENT text names a REQUEST's unwritten
                // line, and this is a command's.
                SessionJob::Ctl(command) => {
                    let _ = command
                        .reply
                        .send(CtlOutcome::Dead("the engine is not running".to_string()));
                }
                // The slot table read answers nothing: its waiter reads the
                // dropped reply as the task's end (the wiring's `Died`), and a
                // table of a dead engine has no rows to give.
                SessionJob::Slots(_) => {}
            }
        }
    }

    /// End one core's REQUEST with the not-sent `Died` and take the whole core. A core whose
    /// request side is gone (`LE1b` r1c F1) has nothing left to answer: it just goes. The pass
    /// loop ends a request the same way when the engine's EOF says no next run may start
    /// (`LE1b` r1c F2, `session_run_passes`).
    pub(super) fn end_core(&mut self, id: usize) {
        if let Some(req) = self
            .cores
            .get_mut(id)
            .and_then(Option::as_mut)
            .and_then(|live| live.req.as_mut())
        {
            req.bound = Bound::Over;
            // TM9: the death ending adds the request's figures before its terminal - the
            // `ending` flag keeps a request that already ended (a stalled stream, an error
            // end) from adding them twice.
            req.note_ending(None);
            if !req.stalled {
                req.producer.error(EngineError::Died {
                    note: NOT_SENT.to_string(),
                });
                req.producer.end();
            }
        }
        // TM9: the live count follows REQUESTS, not cores - the `note_ending` above
        // decrements it once for a core whose request side is live, and a core whose
        // request side is gone already ended its request, so the death path adds no
        // count change of its own.
        if let Some(slot) = self.cores.get_mut(id) {
            *slot = None;
        }
        // `LE1b` r1d M3 (stop table B23): the core's routing claims go with it, as in
        // `drop_core` - no stale `slot_owner`/`ctl_owner`/`prompt_q` entry names a gone id.
        self.release_claims(id);
    }
}
