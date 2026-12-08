//! The session task's seam: one task per running engine process, the sole writer of its stdin and
//! the only reader of the routed lines (design `logs/briefs/DESIGN-la4.md` R3, brief
//! `logs/briefs/la4-r3a-session-task.md`).
//!
//! Python runs one thread per request (`ProcessEngine.generate` P2017-2163, `generate_batched`
//! P1417-1867), all of them sharing the engine's queues and slot tables. Here ONE task owns them:
//! the [`Lines`](super::lines::Lines) receivers, the owner thread's stdin door, the
//! [`SlotBoard`](crate::basalt::session::SlotBoard) and every live core, and it hands each core
//! what Python's request thread read off its own queue:
//!
//! * the control lines go to the core that HOLDS the lines - `_control` reads `self.lines` only
//!   while it holds the `self.ctl` lock (P1070-1164), and `SlotBoard::ctl_free` is that lock: the
//!   transition inside a core's step names the new holder, and a line that arrives while nobody
//!   holds them waits in the queue, exactly as it waits in `self.lines`;
//! * a `PROMPT ` reply goes to the next core in the order its hold was written - `prompt_lock`,
//!   "the answers come in the order the prompts were sent" (P1885);
//! * a slot line goes to the core that owns that slot: `slot_thread` belongs to whoever claimed
//!   it (P2000-2007) and the stream reads `self.slot_q[slot]` (P1749); the claim is visible here
//!   as the core's `SGEN`/`BGEN` for that slot.
//!
//! R3a is the BATCHED engine (`INFO batch_slots` > 0) through
//! [`BatchCore`](crate::basalt::session::batch::BatchCore); R3b added the SOLO engine (an `INFO`
//! with no `batch_slots`: one `SoloCore` at a time on the control lines, P2017-2163), the
//! cancel/drop path (the shared [`GenState`] watched by the task) and the per-request silence
//! bounds ([`SilenceBounds`]). What this file holds is the seam every other module may speak
//! through - the sink, the request, the handle: starting the task is
//! [`session_run`](super::session_run), what the task does with one event is
//! [`session_run_steps`](super::session_run_steps), and what [`Backend::generate`] asks of it is
//! [`session_wiring`](super::session_wiring).
//!
//! [`Backend::generate`]: crate::backend::Backend::generate
//! [`GenState`]: crate::generate::GenState

use std::time::Duration;

use tokio::sync::mpsc;

use crate::basalt::wire::Logprobs;
use crate::generate::{Delta, GenRequest, Producer};
use crate::outcome::EngineError;

/// The per-request silence bounds the task holds its cores to (R3b concern 3, the integrator's
/// rule at `docs/followups.md:102`: every adapter bounds engine silence itself).
///
/// * `first_token` bounds the wait from a run's start to its first token - the
///   `FIRST_TOKEN_S` of the `openai_child` path is the model
///   (`openai_child/stream.rs:792-799, 818-825`);
/// * `stall` bounds the gap between two outputs once the run speaks (`stream.rs:810-813`, "a
///   read that produces no frame for `stall`").
///
/// A bound that runs out ends the request's stream with
/// [`EngineError::TimedOut`](crate::outcome::EngineError::TimedOut) and hands the core
/// [`Input::ConsumerLeft`](crate::basalt::session::Input::ConsumerLeft), which stops and drains
/// it as its phase says. Production takes [`crate::bounds::FIRST_TOKEN_S`] and
/// [`crate::bounds::STREAM_STALL_S`]; a test shrinks them where the task is spawned
/// ([`SessionTask::spawn`](super::session_run::SessionTask::spawn)).
#[derive(Debug, Clone, Copy)]
pub struct SilenceBounds {
    /// The bound of the wait for the run's first token.
    pub first_token: Duration,
    /// The bound of one gap between two outputs of a run that has spoken.
    pub stall: Duration,
}

impl SilenceBounds {
    /// The production bounds: [`crate::bounds::FIRST_TOKEN_S`] and
    /// [`crate::bounds::STREAM_STALL_S`] - no new constants.
    #[must_use]
    pub fn production() -> Self {
        Self {
            first_token: Duration::from_secs(crate::bounds::FIRST_TOKEN_S),
            stall: Duration::from_secs(crate::bounds::STREAM_STALL_S),
        }
    }
}

/// `raise EngineDied("the engine is unavailable; this request was not sent")` (P2025): the answer
/// of a `generate` whose engine is not running.
pub(super) const NOT_SENT: &str = "the engine is unavailable; this request was not sent";

/// A request's sink: token ids in, [`Delta`]s out (design decision 4). The wiring puts the
/// detokenizer, the parser and the [`Shaper`](crate::shaping) behind it; the session task only
/// feeds it ids and hands what it returns to the request's [`Producer`].
pub trait TokenSink: Send {
    /// One decoded token, with the `P`/`BP` logprobs that came ahead of it when the request asked
    /// for any. The Delta is this token's part of the reply: empty while the sink still holds the
    /// text (a partial UTF-8 sequence, an unfinished parser span).
    fn push(&mut self, id: u32, logprobs: Option<Logprobs>) -> Delta;

    /// The reply ended: whatever the sink still holds, as its last Delta.
    fn finish(&mut self) -> Delta;
}

/// The test sink: a token id below 256 is that byte of text, every other id is ignored, and the
/// bytes of no completed UTF-8 sequence are decoded lossily at [`TokenSink::finish`].
#[derive(Clone, Debug, Default)]
pub struct ByteSink {
    held: Vec<u8>,
}

impl ByteSink {
    /// An empty sink.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

impl TokenSink for ByteSink {
    fn push(&mut self, id: u32, _logprobs: Option<Logprobs>) -> Delta {
        let mut text = String::new();
        if let Ok(byte) = u8::try_from(id) {
            self.held.push(byte);
            loop {
                match std::str::from_utf8(&self.held) {
                    Ok(all) => {
                        text.push_str(all);
                        self.held.clear();
                        break;
                    }
                    // A broken sequence is what `finish` would decode lossily anyway: replace it
                    // where it stands and keep the bytes behind it.
                    Err(e) if e.error_len().is_some() => {
                        let good = e.valid_up_to();
                        let bad = good + e.error_len().unwrap_or(1);
                        text.push_str(String::from_utf8_lossy(&self.held[..good]).as_ref());
                        self.held.drain(..bad);
                    }
                    Err(_) => break,
                }
            }
        }
        Delta {
            content: text,
            ..Delta::default()
        }
    }

    fn finish(&mut self) -> Delta {
        Delta {
            content: String::from_utf8_lossy(&self.held).into_owned(),
            ..Delta::default()
        }
    }
}

/// One request handed to the session task, with the [`Producer`] its sink's Deltas go to.
pub struct SessionRequest {
    /// The engine-neutral request: its prompt, its cap, its sampling words.
    pub request: GenRequest,
    /// Where the Deltas, the end and the error go.
    pub producer: Producer,
}

/// A per-request sink maker: "the wiring supplies" the sink (design decision 4) and the session
/// task asks for one per request.
pub type SinkMaker = std::sync::Arc<dyn Fn() -> Box<dyn TokenSink> + Send + Sync + 'static>;

/// The session task of one live engine process: what [`Backend::generate`] hands its requests to.
///
/// [`Backend::generate`]: crate::backend::Backend::generate
#[derive(Clone)]
pub struct SessionHandle {
    tx: mpsc::UnboundedSender<SessionRequest>,
    generation: u64,
    replica: u64,
}

impl SessionHandle {
    /// The handle of the task [`session_run`](super::session_run) started for this generation of
    /// this replica.
    pub(super) fn new(tx: mpsc::UnboundedSender<SessionRequest>, replica: u64, generation: u64) -> Self {
        Self {
            tx,
            generation,
            replica,
        }
    }

    /// The generation of the process this task owns.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// The replica this task was started for.
    #[must_use]
    pub fn replica(&self) -> u64 {
        self.replica
    }

    /// Hand the request to the session task.
    ///
    /// # Errors
    /// [`EngineError::Died`] with [`NOT_SENT`]: the task ended with its engine process, so the
    /// request was never written.
    pub fn submit(&self, request: SessionRequest) -> Result<(), EngineError> {
        self.tx.send(request).map_err(|_| EngineError::Died {
            note: format!("the session task of generation {} is gone; {NOT_SENT}", self.generation),
        })
    }
}
