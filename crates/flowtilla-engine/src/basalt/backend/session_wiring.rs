//! What [`BasaltBackend`] does with a request (brief `logs/briefs/la4-r3a-session-task.md` item 3,
//! the 400-line rule split): [`Backend::generate`]'s lease rules and the two ways the wiring hands
//! a process to its session task. The task itself is [`session_run`](super::session_run), its seam
//! is [`session_task`](super::session_task).
//!
//! [`BasaltBackend`]: super::life::BasaltBackend

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use crate::backend::{Ready, SlotTable};
use crate::basalt::argv::Vision;
use crate::basalt::render::RenderModel;
use crate::generate::{channel, GenRequest, GenStream, Lease};
use crate::outcome::{EngineError, EngineResult};

use super::life::BasaltBackend;
use super::lines::Lines;
use super::session_run::{BackendLinks, SessionTask};
use super::session_task::{EncodeOutcome, SessionHandle, SessionRequest, SilenceBounds, SinkMaker, NOT_SENT};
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
        let handle = self.lease_handle(lease, "request")?;
        // A `Prompt::Messages` is refused once the request is in: the refusal is the request's,
        // not the launch's, and it goes back on the request's own stream.
        let (stream, producer) = channel();
        handle.submit(SessionRequest {
            request,
            producer,
            embeddings: None,
        })?;
        Ok(stream)
    }

    /// The lease rules every way into the session task runs first - [`generate_engine`](Self::generate_engine)'s
    /// and the encode API's alike: the engine must be [`RunState::Running`], the lease must
    /// name its live generation and replica, and the live session task must be the one that
    /// generation's. `what` is the noun the refusal texts name ("request" / "encode"). Python's
    /// counterpart is the `alive()` check `_encode` and `generate` open with (process.py:931-932,
    /// P2020-2024) behind the service's `ensure_loaded`.
    ///
    /// # Errors
    /// [`EngineError::Died`] with [`NOT_SENT`] when the engine is not running or no task owns
    /// it, and with the lease's own text when the lease does not name it.
    fn lease_handle(&self, lease: Lease, what: &str) -> EngineResult<SessionHandle> {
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
                    "the {what}'s lease names generation {}, which this engine {left}: it runs {running}",
                    lease.generation
                ),
            });
        }
        // The borrow is gone at the end of this statement: no watch borrow may reach the await.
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
                    "the {what}'s lease names replica {}, which this backend is not: it serves replica {}",
                    lease.replica,
                    handle.replica()
                ),
            });
        }
        Ok(handle)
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
    ///
    /// `MV1b` slice 6: public for the same reason `spawn_session` is - the
    /// media path's e2e tests attach a session carrying a render, the way the
    /// server's start-up wiring does.
    #[must_use]
    pub fn spawn_session_rendered(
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
        // MV1b slice 6: the media book - the vision cache every parked
        // request's pipeline spends, the engine's live `VIDEO ` line watch the
        // video check reads, and whether the engine was started with image
        // input at all. A scratch directory that cannot be claimed leaves the
        // session unattached: its requests owe the not-sent death as any
        // unattached engine's do.
        let Ok(vision) = self.vision() else {
            return None;
        };
        // Phase 4: the RESOLVED vision kind of this start (the spec's own
        // `--vision` over the model-wide option) and the sidecar encoder it
        // claimed, when the kind is one. The gates read the resolved kind - a
        // placement that overrides the model's vision reaches them - and the
        // media pipeline encodes through the sidecar's pipe when there is one.
        let resolved = self.resolved_vision();
        let sidecar = (resolved == Vision::Sidecar).then(|| self.sidecar()).flatten();
        let handle =
            SessionTask::spawn(
                lines,
                ready,
                BackendLinks {
                    door,
                    figures: Arc::clone(&self.conv_figures),
                    tm9: Arc::clone(&self.tm9),
                    suspend: self.suspend.watch_state(),
                    render,
                    vision: Arc::clone(vision),
                    video: self.video_watch(),
                    // Phase 4: the resolved kind the engine launched with (Fix 1's
                    // gates read it; `Off` is the no-vision text, a sidecar now
                    // ENCODES through its own process instead of being refused).
                    vision_mode: resolved,
                    sidecar,
                    // EU2 PR2: the profile picked at READY, from the backend's
                    // watch (set in `after_ready` before any session spawns).
                    wire_profile: self.wire_profile.borrow().clone().unwrap_or(
                        crate::basalt::wire_profile::WireProfile {
                            protocol: crate::basalt::wire_profile::ProtocolId::V010,
                            version: None,
                            pmatch_turn: true,
                            media_cache: false,
                            fallback: true,
                            unverified: false,
                        },
                    ),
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

    /// Every uncached image in ONE `ENC` line over the engine pipe (`MV1b` slice
    /// 5; Python's `ProcessEngine.encode_images`, process.py:905-909): the
    /// engine's in-process encoder reads each `(image, out)` pair and answers
    /// one `ENC OK <n> <nx> <ny> <ms>` line per image, in order. This returns
    /// the reply payloads - `line[4:]` of each `ENC OK ` (process.py:954), i.e.
    /// `OK <n> <nx> <ny> <ms>` - which the vision cache's [`Encoder`] seam
    /// (slice 3) consumes; slice 6 drives the cache with them.
    ///
    /// The lease rules are [`generate_engine`](Self::generate_engine)'s: an
    /// engine that is not Running, a lease of a generation it has left, or a
    /// handle of another replica is refused before the pipe is touched
    /// (Python's `ensure_loaded` + `alive()` check, P931-932). `timeout` is the
    /// answer's bound - Python's `ENC_TIMEOUT_S = 300.0` (P903) in production,
    /// shrunk by a test; past it the engine is retired and the next request
    /// restarts fresh (P919-929).
    ///
    /// # Errors
    /// [`EngineError::Died`] when the engine is not running, the lease does not
    /// name it, or the encode died/timed out; [`EngineError::Failed`] with the
    /// 400 when the engine answered `ENC ERR <why>` (Python's `ValueError`,
    /// P955-956: "the image could not be read: {why}").
    pub async fn encode_images(
        &self,
        lease: Lease,
        jobs: &[(PathBuf, PathBuf)],
        timeout: Duration,
    ) -> EngineResult<Vec<String>> {
        let pairs: Vec<(String, String)> = jobs.iter().map(|(img, out)| (path_word(img), path_word(out))).collect();
        let line = crate::basalt::wire::Command::Enc(pairs).to_parts().0;
        self.encode_job(lease, line, "image", jobs.len(), timeout).await
    }

    /// One video through `ENCV` over the engine pipe (`MV1b` slice 5; Python's
    /// `ProcessEngine.encode_video`, process.py:911-914): the engine reads the
    /// video file, writes one record per group to `out`, and answers one
    /// `ENC OK <groups> <nx> <ny> <ms> <time,...>` line. This returns that
    /// line's payload (`OK <groups> ...`), which the vision cache parses into
    /// [`VideoRows`](crate::basalt::vision::video::VideoRows).
    ///
    /// As [`encode_images`](Self::encode_images) for the lease rules, the bound
    /// and the errors (the refusal text names the video: "the video could not
    /// be read: {why}", P956).
    ///
    /// # Errors
    /// As [`encode_images`](Self::encode_images), with the video's refusal text.
    pub async fn encode_video(
        &self,
        lease: Lease,
        video: &Path,
        out: &Path,
        words: &str,
        timeout: Duration,
    ) -> EngineResult<String> {
        let line = crate::basalt::wire::Command::EncV {
            video: path_word(video),
            out: path_word(out),
            words: words.to_string(),
        }
        .to_parts()
        .0;
        let outcome = self.encode_job(lease, line, "video", 1, timeout).await?;
        // One owed reply for the video (P909): the single payload.
        outcome.into_iter().next().ok_or_else(|| EngineError::Died {
            note: "the engine answered no video".to_string(),
        })
    }

    /// The body of the two ways above: the lease rules, the handle, the job and
    /// the answer's mapping. `what` is the noun Python's texts name ("image" /
    /// "video", P956, P961); `replies` the lines owed (P905, P909).
    async fn encode_job(
        &self,
        lease: Lease,
        line: String,
        what: &str,
        replies: usize,
        timeout: Duration,
    ) -> EngineResult<Vec<String>> {
        let answered = self.encode_submit(lease, line, what, replies, timeout)?;
        // The task answers every job it took: a lost answer means it ended with
        // the engine - Python's EOF, `EngineDied("the engine ended")` (P952-953).
        match answered
            .await
            .unwrap_or_else(|_| EncodeOutcome::Dead("the engine ended".to_string()))
        {
            EncodeOutcome::Lines(lines) => Ok(lines),
            EncodeOutcome::Refused(why) => Err(refusal_error(what, &why)),
            EncodeOutcome::Dead(note) => Err(EngineError::Died { note }),
        }
    }

    /// The lease rules and the handle lookup, then the job onto the task's
    /// channel: the answer comes back as the engine's replies, its refusal or
    /// its death. Shared by [`encode_images`](Self::encode_images),
    /// [`encode_video`](Self::encode_video) and the vision cache's
    /// [`Encoder`](crate::basalt::vision::cache::Encoder) bridge
    /// ([`PipeEncoder`](super::encode::PipeEncoder)), so all three run the same
    /// `ensure_loaded` + `alive()` check Python's `_encode` opens with
    /// (process.py:931-932).
    ///
    /// # Errors
    /// [`EngineError::Died`] when the engine is not Running, the lease does not
    /// name it, or the session task is gone.
    pub(crate) fn encode_submit(
        &self,
        lease: Lease,
        line: String,
        what: &str,
        replies: usize,
        timeout: Duration,
    ) -> EngineResult<tokio::sync::oneshot::Receiver<EncodeOutcome>> {
        let handle = self.lease_handle(lease, "encode")?;
        handle
            .encode(line, what, replies, timeout)
            .map_err(|_| EngineError::Died {
                note: NOT_SENT.to_string(),
            })
    }
}

/// A path as the engine's line carries it: Python writes the `Path`'s `str`
/// (process.py:905 joins `f"{img} {out}"`), and a non-UTF-8 path reads through
/// `display`'s lossy form rather than failing the encode.
fn path_word(path: &Path) -> String {
    path.display().to_string()
}

/// Python's `ValueError` of an `ENC ERR ` answer (process.py:955-956): "the
/// {image|video} could not be read: {why}", an empty `why` reading "the engine
/// refused it" - the 400 `invalid_request_error` the service raises it as.
fn refusal_error(what: &str, why: &str) -> EngineError {
    let why = why.trim();
    let why = if why.is_empty() { "the engine refused it" } else { why };
    EngineError::Failed {
        status: Some(400),
        kind: "invalid_request_error".to_string(),
        message: format!("the {what} could not be read: {why}"),
    }
}

/// The bound of the board's slot-table read: the task answers a [`SessionJob::Slots`]
/// with its next step, so this only bounds a task that is stuck mid-line.
const SLOTS_REPLY: Duration = Duration::from_secs(10);
