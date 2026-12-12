//! What [`BasaltBackend`] does with a request (brief `logs/briefs/la4-r3a-session-task.md` item 3,
//! the 400-line rule split): [`Backend::generate`]'s lease rules and the two ways the wiring hands
//! a process to its session task. The task itself is [`session_run`](super::session_run), its seam
//! is [`session_task`](super::session_task).
//!
//! [`BasaltBackend`]: super::life::BasaltBackend

use std::sync::Arc;
use std::time::Duration;

use crate::backend::{Ready, SlotTable};
use crate::basalt::render::RenderModel;
use crate::generate::{channel, GenRequest, GenStream, Lease};
use crate::outcome::{EngineError, EngineResult};

use super::life::BasaltBackend;
use super::lines::Lines;
use super::session_run::{BackendLinks, SessionTask};
use super::session_task::{SessionHandle, SessionRequest, SilenceBounds, SinkMaker, NOT_SENT};
use super::state::RunState;

impl BasaltBackend {
    /// The body of [`Backend::generate`] (R3a): the lease rules the trait asks the engine itself
    /// to check - a lease of a generation this engine has left or has not reached, or one naming
    /// another replica, is refused before the engine is touched - and then the request goes to the
    /// session task of the live process. Nothing is awaited: the submit is a channel hand-over.
    ///
    /// [`Backend::generate`]: crate::backend::Backend::generate
    pub(super) fn generate_engine(&self, lease: Lease, request: GenRequest) -> EngineResult<GenStream> {
        // S2 (fix run fb2): the backend never writes to a suspended process. Python's service
        // wakes the engine before any request (`basalt @ 0db0a4faa, serve/service.py` 489-490)
        // and holds its FIFO across the sleep (serve/engine/process.py P788-805), so the request
        // waits and runs on the woken engine. This engine has no FIFO to hold it in: the
        // intentional divergence ends the request at once with `Asleep` - "wake, then retry",
        // never a client failure - while the sleep book (`SuspendBook::accepts_requests`) says
        // the engine is asleep or going to sleep.
        if !self.suspend.accepts_requests() {
            return Err(EngineError::Asleep);
        }
        let running = match self.state() {
            RunState::Running { generation, .. } => generation.0,
            RunState::Down | RunState::Starting { .. } | RunState::Forked { .. } | RunState::Exited { .. } => {
                return Err(EngineError::Died {
                    note: NOT_SENT.to_string(),
                })
            }
        };
        if lease.generation != running {
            let left = if lease.generation < running {
                "has left"
            } else {
                "has not reached yet"
            };
            return Err(EngineError::Died {
                note: format!(
                    "the request's lease names generation {}, which this engine {left}: it runs {running}",
                    lease.generation
                ),
            });
        }
        // The borrow is gone at the end of this statement: no watch borrow may reach the submit.
        let Some(handle) = self.session.borrow().clone() else {
            return Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
        };
        if handle.generation() != running {
            return Err(EngineError::Died {
                note: format!("no session task owns generation {running} of this engine any more"),
            });
        }
        if handle.replica() != lease.replica {
            return Err(EngineError::Died {
                note: format!(
                    "the request's lease names replica {}, which this backend is not: it serves replica {}",
                    lease.replica,
                    handle.replica()
                ),
            });
        }
        // A `Prompt::Messages` is refused once the request is in: the refusal is the request's,
        // not the launch's, and it goes back on the request's own stream.
        let (stream, producer) = channel();
        handle.submit(SessionRequest { request, producer })?;
        Ok(stream)
    }

    /// The wiring's way in (R3a): the session task of the process whose [`Lines`] the
    /// [`LinesInbox`](super::lines::LinesInbox) handed over, started on this backend's stdin door
    /// and attached with [`BasaltBackend::attach_session`]. `None` when no process runs, or when
    /// the [`Lines`] belong to another generation (fix run fb2 M7) - the [`Lines`] of a process
    /// that is not the live one have no task to own them.
    ///
    /// `sinks` is the integrator's decision 4: one sink per request, the detokenizer, parser and
    /// shaper behind it.
    #[must_use]
    pub fn spawn_session(&self, lines: Lines, ready: &Ready, replica: u64, sinks: SinkMaker) -> Option<SessionHandle> {
        self.spawn_session_with(lines, ready, replica, sinks, SilenceBounds::production())
    }

    /// The same with the silence bounds named (R3b concern 3): a test shrinks them where a
    /// stub engine goes silent on purpose; production takes the [`spawn_session`] defaults.
    ///
    /// [`spawn_session`]: Self::spawn_session
    #[must_use]
    pub fn spawn_session_with(
        &self,
        lines: Lines,
        ready: &Ready,
        replica: u64,
        sinks: SinkMaker,
        bounds: SilenceBounds,
    ) -> Option<SessionHandle> {
        self.attach_session_task(lines, ready, replica, sinks, bounds, None)
    }

    /// The wiring's way in with the model's chat render (C1a): [`spawn_session`] with the render
    /// the attached sessions render a `Prompt::Messages` with
    /// ([`ServedBasalt::with_render`](crate::basalt::served::ServedBasalt::with_render)). `None` is
    /// [`spawn_session`] itself - a message list stays refused (`session_map.rs`).
    #[must_use]
    pub(crate) fn spawn_session_rendered(
        &self,
        lines: Lines,
        ready: &Ready,
        replica: u64,
        sinks: SinkMaker,
        render: Option<Arc<RenderModel>>,
    ) -> Option<SessionHandle> {
        self.attach_session_task(lines, ready, replica, sinks, SilenceBounds::production(), render)
    }

    /// The body of the three ways in: the live generation, the M7 one-queue-set rule, the stdin
    /// door and [`SessionTask::spawn`], which carries `render` on to the task it starts.
    #[must_use]
    fn attach_session_task(
        &self,
        lines: Lines,
        ready: &Ready,
        replica: u64,
        sinks: SinkMaker,
        bounds: SilenceBounds,
        render: Option<Arc<RenderModel>>,
    ) -> Option<SessionHandle> {
        let generation = match self.state() {
            RunState::Running { generation, .. } => generation.0,
            RunState::Down | RunState::Starting { .. } | RunState::Forked { .. } | RunState::Exited { .. } => {
                return None
            }
        };
        // M7 (fix run fb2): one queue set, one process (P441-457, P478). `Lines` of a start that
        // was dropped, or of the process before a restart, are dropped here: attaching them to
        // the CURRENT generation would hand it a task reading dead queues.
        if lines.generation != generation {
            drop(lines);
            return None;
        }
        let door = self.commands()?;
        let handle = SessionTask::spawn(
            lines,
            ready,
            BackendLinks {
                door,
                figures: Arc::clone(&self.conv_figures),
                tm9: Arc::clone(&self.tm9),
                suspend: self.suspend.watch_state(),
                render,
            },
            replica,
            generation,
            sinks,
            bounds,
        );
        self.attach_session(handle.clone());
        Some(handle)
    }

    /// The wiring's hook (R3): a session task started elsewhere, published as the task of this
    /// backend's live process. A task of a generation that is no longer running is invisible to the
    /// request path: [`Backend::generate`](crate::backend::Backend::generate) compares the task's
    /// generation with the live one.
    pub fn attach_session(&self, handle: SessionHandle) {
        self.session.send(Some(handle)).ok();
    }

    /// The body of [`Backend::slots`] (R6): the live session task answers its board back
    /// over the channel - the same lease rules as [`generate_engine`](Self::generate_engine)
    /// run first - and a task that took the read and never answered (it is between lines,
    /// or it died mid-handshake) is a timeout, not a hang.
    ///
    /// [`Backend::slots`]: crate::backend::Backend::slots
    pub(super) async fn slots_engine(&self) -> EngineResult<SlotTable> {
        let running = match self.state() {
            RunState::Running { generation, .. } => generation.0,
            RunState::Down | RunState::Starting { .. } | RunState::Forked { .. } | RunState::Exited { .. } => {
                return Err(EngineError::Died {
                    note: NOT_SENT.to_string(),
                });
            }
        };
        // The borrow ends with the statement: no watch borrow may reach the await.
        let Some(handle) = self.session.borrow().clone() else {
            return Err(EngineError::Died {
                note: NOT_SENT.to_string(),
            });
        };
        if handle.generation() != running {
            return Err(EngineError::Died {
                note: format!("no session task owns generation {running} of this engine any more"),
            });
        }
        let answered = handle.slots()?;
        match tokio::time::timeout(SLOTS_REPLY, answered).await {
            Ok(Ok(rows)) => Ok(rows),
            // The task dropped its answer: it ended with its engine process.
            Ok(Err(_)) => Err(EngineError::Died {
                note: "the session task ended with its engine process".to_string(),
            }),
            Err(_) => Err(EngineError::TimedOut {
                op: "slots",
                after_s: SLOTS_REPLY.as_secs().max(1),
            }),
        }
    }
}

/// The bound of the board's slot-table read: the task answers a [`SessionJob::Slots`]
/// with its next step, so this only bounds a task that is stuck mid-line.
const SLOTS_REPLY: Duration = Duration::from_secs(10);
