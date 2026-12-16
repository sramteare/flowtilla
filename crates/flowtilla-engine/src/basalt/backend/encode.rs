//! The vision cache's [`Encoder`] seam over the engine pipe (`MV1b` slice 5):
//! `serve/engine/vision.py`'s `EngineVision` half drives the cache with an
//! encoder that owns the pipe; here the encoder is [`PipeEncoder`], which hands
//! every uncached image batch and every video to the session task as one
//! `ENC`/`ENCV` job (process.py:905-914) and blocks its calling thread for the
//! engine's replies.
//!
//! The cache holds its lock across the encoder call - as the Python's does
//! (`vision.py` 727-733: "the lock is held across the call") - so the encoder
//! must block: [`PipeEncoder`] does it with a tokio runtime handle, which means
//! it must run OFF the session task's loop and off any async task: a
//! `tokio::task::spawn_blocking` thread is the shape (the media read/normalize
//! precedent, `session_run_steps.rs`'s `spawn_encode`). `Handle::block_on`
//! panics with a clear message when it is called from inside an async task
//! instead - a misuse the panic names, never a silent hang: the session task
//! keeps running on the runtime's workers and answers the job either way.
//!
//! The lease rules are the backend's ([`encode_submit`](super::session_wiring::BasaltBackend::encode_submit)):
//! an engine that is not Running, or a lease it has left, refuses the encode
//! before the pipe is touched - Python's `_encode` opens with the same
//! `alive()` check (process.py:931-932).

use std::path::{Path, PathBuf};
use std::time::Duration;

use tokio::runtime::Handle;
use tokio::sync::{mpsc, oneshot};

use crate::basalt::vision::cache::{EncodeFailure, Encoder};
use crate::generate::Lease;
use crate::outcome::{EngineError, EngineResult};

use super::life::BasaltBackend;
use super::session_task::{EncodeCommand, EncodeOutcome, SessionJob};

/// The encoder the vision cache drives over the engine pipe (`MV1b` slice 5).
///
/// One per encode run: the cache calls [`Encoder::encode_images`] once per
/// request (every uncached image in one line, process.py:905) and
/// [`Encoder::encode_video`] once per video (process.py:911), and the job waits
/// for the control lines the way Python's `_encode` waits for the FIFO and the
/// `ctl` lock (process.py:934-940).
pub struct PipeEncoder<'a> {
    backend: &'a BasaltBackend,
    lease: Lease,
    timeout: Duration,
    runtime: Handle,
}

impl<'a> PipeEncoder<'a> {
    /// The encoder over one backend's live engine, under one lease. `timeout`
    /// is the answer's bound: Python's `ENC_TIMEOUT_S = 300.0`
    /// (process.py:903) in production - [`crate::bounds::VISION_ENCODE_S`] -
    /// and a test shrinks it; past it the session task retires the engine and
    /// the job answers its death (process.py:919-929).
    ///
    /// # Errors
    /// [`EngineError::Died`] when no tokio runtime handle is reachable: the
    /// bridge blocks its thread, and a thread outside the runtime has nothing
    /// to block on. Call it from a runtime thread (a `spawn_blocking` task
    /// carries one).
    pub fn new(backend: &'a BasaltBackend, lease: Lease, timeout: Duration) -> EngineResult<Self> {
        let runtime = Handle::try_current().map_err(|_| EngineError::Died {
            note:
                "the encode bridge blocks its thread: it needs a tokio runtime handle, which only a runtime thread has"
                    .to_string(),
        })?;
        Ok(Self {
            backend,
            lease,
            timeout,
            runtime,
        })
    }
}

impl Encoder for PipeEncoder<'_> {
    /// Every uncached image in ONE `ENC` line (process.py:905-909): the replies
    /// are the `line[4:]` payloads, one per job, in order (process.py:954).
    fn encode_images(&mut self, jobs: &[(PathBuf, PathBuf)]) -> Result<Vec<String>, EncodeFailure> {
        let line = enc_images_line(jobs);
        self.round_trip(&line, "image", jobs.len())
    }

    /// One video through `ENCV` (process.py:911-914): the single
    /// `OK <groups> <nx> <ny> <ms> <time,...>` payload.
    fn encode_video(&mut self, video: &Path, part: &Path, words: &str) -> Result<String, EncodeFailure> {
        let line = enc_video_line(video, part, words);
        one_video_line(self.round_trip(&line, "video", 1)?)
    }
}

impl PipeEncoder<'_> {
    /// One job over the pipe: submit under the lease, block the calling thread
    /// for the answer, map it the way the cache's `EncodeFailure` reads it -
    /// the engine's `ENC ERR <why>` is the refusal with the `why` RAW (the
    /// cache builds "the {image|video} could not be read: {why}" itself,
    /// `cache.rs`'s `encode_failure`), the death is the death.
    fn round_trip(&self, line: &str, what: &str, replies: usize) -> Result<Vec<String>, EncodeFailure> {
        let answered = match self
            .backend
            .encode_submit(self.lease, line.to_string(), what, replies, self.timeout)
        {
            Ok(answered) => answered,
            Err(EngineError::Died { note }) => return Err(EncodeFailure::Died(note)),
            Err(other) => return Err(EncodeFailure::Died(other.to_string())),
        };
        // The block: the session task runs on the runtime's other threads and
        // answers the job (or retires the engine at the deadline).
        encode_answer(&self.runtime, answered)
    }
}

/// The encode bridge the session task's OWN media pipeline drives (`MV1b`
/// slice 6): the same [`Encoder`] shape as [`PipeEncoder`] - one call per
/// batch, the calling thread blocked for the answer - but the jobs go through
/// the task's own request channel ([`SessionJob::Encode`]) instead of the
/// backend's lease-checked API. The task IS the engine's task, so its own jobs
/// need no lease and the bridge needs no backend reference; the task answers
/// them exactly as it answers an external one - the same `enc_q` serialization,
/// bound, retire and EOF - so the two bridges can never drift.
///
/// It runs on a `spawn_blocking` thread like [`PipeEncoder`] (the cache holds
/// its lock across the call), and `Handle::block_on` panics with the same
/// clear message when it is called from inside an async task instead.
pub struct TaskEncoder {
    tx: mpsc::UnboundedSender<SessionJob>,
    timeout: Duration,
    runtime: Handle,
}

impl TaskEncoder {
    /// The encoder over one session task's own request channel. `timeout` is
    /// the answer's bound, as [`PipeEncoder::new`]'s.
    ///
    /// # Errors
    /// [`EngineError::Died`] when no tokio runtime handle is reachable, as
    /// [`PipeEncoder::new`] answers.
    pub fn new(tx: mpsc::UnboundedSender<SessionJob>, timeout: Duration) -> EngineResult<Self> {
        let runtime = Handle::try_current().map_err(|_| EngineError::Died {
            note:
                "the encode bridge blocks its thread: it needs a tokio runtime handle, which only a runtime thread has"
                    .to_string(),
        })?;
        Ok(Self { tx, timeout, runtime })
    }
}

impl Encoder for TaskEncoder {
    /// Every uncached image in ONE `ENC` line (process.py:905-909), as
    /// [`PipeEncoder::encode_images`] answers.
    fn encode_images(&mut self, jobs: &[(PathBuf, PathBuf)]) -> Result<Vec<String>, EncodeFailure> {
        let line = enc_images_line(jobs);
        self.round_trip(&line, "image", jobs.len())
    }

    /// One video through `ENCV` (process.py:911-914), as
    /// [`PipeEncoder::encode_video`] answers.
    fn encode_video(&mut self, video: &Path, part: &Path, words: &str) -> Result<String, EncodeFailure> {
        let line = enc_video_line(video, part, words);
        one_video_line(self.round_trip(&line, "video", 1)?)
    }
}

impl TaskEncoder {
    /// One job over the task's own channel: submit, block the calling thread
    /// for the answer, map it exactly as [`PipeEncoder::round_trip`] maps the
    /// lease-checked submission's. A channel that is gone is the task ending
    /// with its engine process - the death.
    fn round_trip(&self, line: &str, what: &str, replies: usize) -> Result<Vec<String>, EncodeFailure> {
        let (reply, answered) = oneshot::channel();
        let command = EncodeCommand {
            line: line.to_string(),
            what: what.to_string(),
            replies,
            timeout: self.timeout,
            reply,
        };
        if self.tx.send(SessionJob::Encode(command)).is_err() {
            return Err(EncodeFailure::Died(
                "the session task ended with its engine process".to_string(),
            ));
        }
        // The block: the session task runs on the runtime's other threads and
        // answers the job (or retires the engine at the deadline).
        encode_answer(&self.runtime, answered)
    }
}

/// The `ENC` line of one image batch (process.py:905-909): every uncached
/// image in the one line.
fn enc_images_line(jobs: &[(PathBuf, PathBuf)]) -> String {
    let pairs: Vec<(String, String)> = jobs
        .iter()
        .map(|(img, out)| (img.display().to_string(), out.display().to_string()))
        .collect();
    crate::basalt::wire::Command::Enc(pairs).to_parts().0
}

/// The `ENCV` line of one video (process.py:911-914).
fn enc_video_line(video: &Path, part: &Path, words: &str) -> String {
    crate::basalt::wire::Command::EncV {
        video: video.display().to_string(),
        out: part.display().to_string(),
        words: words.to_string(),
    }
    .to_parts()
    .0
}

/// The one line `ENCV` owes (process.py:909): anything else is the engine
/// answering a video with another video's shape.
fn one_video_line(lines: Vec<String>) -> Result<String, EncodeFailure> {
    let mut lines = lines;
    if lines.len() != 1 {
        return Err(EncodeFailure::Died(format!(
            "the engine answered {} lines for the video",
            lines.len()
        )));
    }
    Ok(lines.pop().unwrap_or_default())
}

/// The answer's mapping, shared by both bridges: the engine's `ENC ERR <why>`
/// is the refusal with the `why` RAW (the cache builds
/// "the {image|video} could not be read: {why}" itself, `cache.rs`'s
/// `encode_failure`), the death is the death. The caller blocks its thread for
/// it - the session task runs on the runtime's other threads and answers the
/// job (or retires the engine at the deadline); a task that ended drops the
/// receiver, Python's EOF `EngineDied("the engine ended")` (process.py:952-953).
fn encode_answer(
    runtime: &Handle,
    answered: tokio::sync::oneshot::Receiver<EncodeOutcome>,
) -> Result<Vec<String>, EncodeFailure> {
    match runtime.block_on(answered) {
        Ok(EncodeOutcome::Lines(lines)) => Ok(lines),
        Ok(EncodeOutcome::Refused(why)) => Err(EncodeFailure::Refused(why)),
        Ok(EncodeOutcome::Dead(note)) => Err(EncodeFailure::Died(note)),
        Err(_) => Err(EncodeFailure::Died("the engine ended".to_string())),
    }
}
