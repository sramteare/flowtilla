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

use tokio::sync::{mpsc, oneshot};

use crate::backend::SlotTable;
use crate::basalt::session::Now;
use crate::basalt::wire::Logprobs;
use crate::generate::{Delta, FinishReason, GenRequest, Producer, Prompt};
use crate::outcome::EngineError;

mod pass_words;
pub use pass_words::PassWords;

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
    /// The engine-silence bound the cores watch (R6): `ENGINE_SILENCE_S` of
    /// `serve/engine/process.py` P73-74 (a run whose engine prints nothing this long is out
    /// of step: the core ends the request and kills the engine, `0.0` waits forever);
    /// production takes `300.0`, a test shrinks it where a stub goes silent on purpose.
    pub engine_silence_s: f64,
}

impl SilenceBounds {
    /// The production bounds: [`crate::bounds::FIRST_TOKEN_S`] and
    /// [`crate::bounds::STREAM_STALL_S`] - no new constants - with Python's `300.0`
    /// engine silence (P74).
    #[must_use]
    pub fn production() -> Self {
        Self {
            first_token: Duration::from_secs(crate::bounds::FIRST_TOKEN_S),
            stall: Duration::from_secs(crate::bounds::STREAM_STALL_S),
            engine_silence_s: 300.0,
        }
    }
}

/// `raise EngineDied("the engine is unavailable; this request was not sent")` (P2025): the answer
/// of a `generate` whose engine is not running.
pub(super) const NOT_SENT: &str = "the engine is unavailable; this request was not sent";

/// The prompt figure a NOT-SENT refusal's ending adds (TM9): the request was taken by the
/// engine layer and refused before a core ran - Python's `busy=True` is set BEFORE
/// `engine.generate` (`basalt @ 0db0a4faa serve/service.py` 1852, the generate at 1925), so
/// its `finally` (2282-2309) adds the figures for this ending too: `prompt +=
/// prompt_tokens_seen(len(ids), last)` with `last = {}` (no DONE arrived - 2286-2288), i.e.
/// the WHOLE prompt, and `written += n` with `n = 0` (nothing was written). The prompt length
/// is the request's own ids; a text prompt's encoded length is the engine's - unknown without
/// a DONE, 0 here, the same documented divergence as `RequestSide::ending_prompt_len`.
pub(super) fn not_sent_prompt_len(request: &GenRequest) -> u32 {
    match &request.input {
        Prompt::Tokens(ids) => u32::try_from(ids.len()).unwrap_or(u32::MAX),
        Prompt::Text(_) | Prompt::Messages(_) => 0,
    }
}

/// A request's sink: token ids in, [`Delta`]s out (design decision 4). The wiring puts the
/// detokenizer, the parser and the [`Shaper`](crate::shaping) behind it; the session task only
/// feeds it ids and hands what it returns to the request's [`Producer`].
pub trait TokenSink: Send {
    /// One decoded token, with the `P`/`BP` logprobs that came ahead of it when the request asked
    /// for any. The Delta is this token's part of the reply: empty while the sink still holds the
    /// text (a partial UTF-8 sequence, an unfinished parser span).
    fn push(&mut self, id: u32, logprobs: Option<Logprobs>) -> Delta;

    /// The sink asks the session to STOP the engine. Read after every push; the first `true`
    /// stops the engine through the same path a client cancel takes; later `true`s change
    /// nothing.
    fn wants_stop(&self) -> bool {
        false
    }

    /// The sink asks for a soft stop (`stop_soon`, P4.10): the session hands
    /// the core `Input::StopSoon` once per pass; the engine keeps writing and
    /// ends on its own DONE/BDONE. Never a cancel.
    fn wants_stop_soon(&self) -> bool {
        false
    }

    /// This sink's words to REPLACE the request's own for pass 1: asked of a fresh sink right
    /// after the maker made it, BEFORE the session sends the first GEN. `Some` must carry
    /// `prompt: None` (pass 1 is the request's own prompt); `None` - the default - keeps the
    /// request's words. The session task asks it (`LE1b` r1b wires that caller; r1a ships the
    /// hook and the session calls neither hook yet).
    fn first_pass(&mut self) -> Option<PassWords> {
        None
    }

    /// The request's grammar as the thinking-off grammar guard leaves it
    /// (basalt v0.10.0 `serve/service.py::Service.run` 57-64): asked of a fresh
    /// sink right after the maker made it, BEFORE the session sends the first
    /// GEN. `Some` - the guard changed the request's grammar - is the compact
    /// JSON the session sends in place of the request's own for every pass;
    /// `None` - the default - keeps the request's grammar.
    fn guarded_grammar(&self) -> Option<String> {
        None
    }

    /// `serve/service.py::Service.run`'s `forced_now and has_grammar` (basalt v0.10.0): a
    /// forced call with thinking off under an object grammar - the guarded one. Asked of a
    /// fresh sink before the first GEN: the session then resolves a rendered text prompt that
    /// ends with the forced opening to ids, as Python's `PromptText.resolve`. `false` - the
    /// default - leaves the prompt as it is.
    fn forced_call_under_grammar(&self) -> bool {
        false
    }

    /// A pass ended; `engine` is that pass's own finish. The session task asks this BEFORE
    /// [`TokenSink::finish`] (`LE1b` r1b wires that caller; r1a ships the hook): `Some` runs
    /// another GEN with these words - `prompt: Some`, the whole prompt so far - instead of
    /// ending the reply, and `finish` comes only after the LAST pass. `None` - the default -
    /// ends it here, as a single-pass reply always did.
    fn next_pass(&mut self, engine: FinishReason) -> Option<PassWords> {
        let _ = engine;
        None
    }

    /// What a pass end asks of the session (C1a round 3b): `next_pass`'s answer plus the two a
    /// rendered prompt's ids need. The session keeps calling `next_pass` until run 2 switches it
    /// over; the default is exactly `next_pass`'s answer, so no sink changes.
    fn pass_step(&mut self, engine: FinishReason) -> PassStep {
        match self.next_pass(engine) {
            Some(words) => PassStep::Next(words),
            None => PassStep::End,
        }
    }

    /// Asked after a [`PassStep::Wait`], once the session filled the prompt's ids cell
    /// ([`PromptIdsCell`]): the parked pass step runs again with the engine it remembered. The
    /// default ends the reply - a sink that never waits is never asked.
    fn resume_pass(&mut self) -> PassStep {
        PassStep::End
    }

    /// The reply ended; `engine` is the engine's own finish (`Cancel` also when the sink's stop
    /// request cancelled it). Returns the [`SinkEnd`]: the last Delta (whatever the sink still
    /// holds), the finish the request reports, the sink's reasoning count, the stop string and
    /// the sink's own n (IR-12: `completion_tokens`, `None` where the sink does not count).
    fn finish(&mut self, engine: FinishReason) -> SinkEnd;
}

/// A rendered prompt's ids, filled in the background by the session (C1a round 3b): the session
/// encodes the prompt it sent as text once, and the sink reads the cell at a pass end - a
/// continuation runs on the ids when they are there, waits for them when the pass may continue,
/// and fails the reply with the error text when the encode failed. `Ok` is the prompt's ids;
/// `Err` is the encode's failure text. Run 2 wires the session's encoder; this run ships the
/// cell and the sink's read of it.
pub type PromptIdsCell = std::sync::Arc<std::sync::OnceLock<Result<std::sync::Arc<[u32]>, String>>>;

/// What a pass end asks of the session (C1a round 3b): the answer of [`TokenSink::pass_step`] and
/// the step [`TokenSink::resume_pass`] re-runs after a [`PassStep::Wait`].
#[derive(Debug, PartialEq, Eq)]
pub enum PassStep {
    /// Run another GEN with these words (a continuation, S2258: the prompt so far plus the pass's
    /// ids and the close's extras).
    Next(PassWords),
    /// End the reply here: `finish` comes next.
    End,
    /// The reply may continue but the prompt's ids are not in the cell yet: the pass parks
    /// WITHOUT ending (the shaper is untouched), and the session fills the cell and asks
    /// [`TokenSink::resume_pass`].
    Wait,
    /// The reply fails with this text: the prompt's encode failed (the cell holds `Err`).
    Fail(String),
}

/// Everything the reply says at its end (IR-1 / IR-2 / IR-12): the last [`Delta`], the finish
/// the request reports, and the figures the engine's `DONE` line does not carry in Python's
/// shape but the `done` dict does: the sink's reasoning token count - `thinking_n`, answered as
/// `done["reasoning_tokens"]` (`basalt @ 0db0a4faa, serve/service.py` 2011, 2381; the Responses
/// route's `output_tokens_details.reasoning_tokens`, `serve/api/responses.py` 622-625) - , the
/// stop string that ended the reply (`done["stop_sequence"]`, `serve/service.py` 2383, read by
/// `serve/api/anthropic.py` 96-98), and the sink's own n (`done["completion_tokens"]`, S2381 /
/// S2633 - the raw loop's stop-id rule of S2494-2497, which the engine's `generated` does not
/// follow).
#[derive(Debug)]
pub struct SinkEnd {
    /// The last Delta: whatever the sink still holds.
    pub delta: Delta,
    /// The finish the request reports.
    pub finish: FinishReason,
    /// The sink's reasoning tokens (`thinking_n`); `ByteSink` has no parser to count with: 0.
    pub reasoning_tokens: u32,
    /// The stop string that ended the reply; `None` when something else ended it (a `ByteSink`
    /// matches no stop strings: none).
    pub stop_sequence: Option<String>,
    /// The sink's own n (Python's `usage.completion_tokens`, `basalt @ 0db0a4faa,
    /// serve/service.py` S2002 chat / S2494-2497 raw: the chat loop's `n += 1` sits
    /// before the stop-id test and the plain stop keeps it, the raw loop breaks on the
    /// end token before `n += 1`); `None` = the sink does not count, the backend keeps
    /// the engine's own count.
    pub completion_tokens: Option<u32>,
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

    fn finish(&mut self, engine: FinishReason) -> SinkEnd {
        SinkEnd {
            delta: Delta {
                content: String::from_utf8_lossy(&self.held).into_owned(),
                ..Delta::default()
            },
            finish: engine,
            // No parser counts reasoning and no matcher hits a stop string here.
            reasoning_tokens: 0,
            stop_sequence: None,
            // The test sink counts nothing: the backend keeps the engine's own count.
            completion_tokens: None,
        }
    }
}

/// One request handed to the session task, with the [`Producer`] its sink's Deltas go to.
pub struct SessionRequest {
    /// The engine-neutral request: its prompt, its cap, its sampling words.
    pub request: GenRequest,
    /// Where the Deltas, the end and the error go.
    pub producer: Producer,
    /// The request's combined media embeddings file (`MV1b` slice 6, fix 1): the
    /// path a resolved media request's spec carries (`SessionSpec::embeddings`,
    /// Python's `run` passing `embeddings` to every `engine.generate`,
    /// process.py 1456, 1721) and the request's side unlinks when it goes
    /// (`RequestSide`'s `Drop`). `None` for every request that carries no media:
    /// a media request reaches the task RESOLVED - ids prompt, settled cap - so
    /// its admission skips the render/encode steps and the file rides the queue
    /// (`solo_q`) like any other request until a core takes it.
    pub embeddings: Option<std::path::PathBuf>,
}

/// One thing handed to the session task on its channel: a request (R3), one
/// control-line command (R4, `logs/briefs/la4-r4-sleep.md`) or the slot table
/// read (R6).
pub enum SessionJob {
    /// A request for one reply (boxed: it dwarfs a control command).
    Request(Box<SessionRequest>),
    /// A `VRAM`/`SLEEP`/`WAKE` command and where its answer goes.
    Ctl(CtlCommand),
    /// The board's slot rows with its queue depth and where the read goes
    /// (R6, `Backend::slots`; TG1b-1 `Backend::slot_table`).
    Slots(oneshot::Sender<SlotTable>),
    /// An `ENC`/`ENCV` line and where its replies go (`MV1b` slice 5): the one
    /// encode job in flight per engine, `process.py`'s `_encode` (P930-965).
    Encode(EncodeCommand),
    Side(SideCommand),
}

pub struct SideCommand {
    pub(super) kind: SideKind,
    pub(super) line: String,
    pub(super) reply: oneshot::Sender<SideOutcome>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SideKind {
    Cache,
    Trace,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SideOutcome {
    Cache(String),
    Trace(String),
    Dead(String),
}

/// One control-line command for the session task: Python's `_vram_command`
/// (process.py P833-865) - the line, its answer's bound, and where the outcome
/// goes. The task owns stdin and the control lines, so it sends this.
pub struct CtlCommand {
    /// `VRAM [mib]`, `SLEEP` or `WAKE` (process.py P780-786).
    pub(super) line: String,
    /// The answer's bound: the `timeout = 120.0` of `ProcessEngine.vram`, shrunk by a test.
    pub(super) timeout: Duration,
    /// Where the outcome goes.
    pub(super) reply: oneshot::Sender<CtlOutcome>,
}

/// How one control-line command ended (the ways out of `_vram_command`'s read loop).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CtlOutcome {
    /// The `VRAM k=v ...` line: its figures, as [`crate::basalt::wire::facts`] keeps them.
    Figures(Vec<(String, String)>),
    /// An `ERR ...` line: the engine refused, alive as it stands, and the text is
    /// its own (P856).
    Refused(String),
    /// The engine is gone or did not answer: Python's `EngineDied` paths - not
    /// running, the write failed, EOF, or the bound retired the engine (P860-865).
    Dead(String),
    /// A request is live, or another command holds the lines: Python's caller holds
    /// the service FIFO and the control lines around a VRAM/SLEEP/WAKE (P788-805).
    Busy,
}

/// The one control command in flight (the Python's caller holding the FIFO and the
/// lines), and the deadline its answer ran out against (P860-865).
pub(super) struct PendingCtl {
    /// The command's first word, as Python names it in the refusal and timeout texts.
    pub(super) what: String,
    /// `_vram_command`'s `deadline = monotonic() + timeout`.
    pub(super) deadline: Now,
    /// Where the outcome goes.
    pub(super) reply: oneshot::Sender<CtlOutcome>,
}

/// One `ENC`/`ENCV` job for the session task (`MV1b` slice 5): Python's
/// `_encode` (process.py:930-965) - the rendered line, the noun its texts name,
/// how many reply lines it owes, its bound, and where the outcome goes. The task
/// owns stdin and the encode replies, so it sends this.
pub struct EncodeCommand {
    /// The rendered `ENC <img> <out> ...` or `ENCV <video> <out> [k=v ...]` line
    /// (process.py:905, 909; [`wire::Command`] renders both).
    pub(super) line: String,
    /// `image` or `video`, the noun Python's refusal and timeout texts name
    /// (process.py:956, 961).
    pub(super) what: String,
    /// The reply lines the command owes: one per image (`ENC OK ...` each) or
    /// one for the video (process.py:905, 909).
    pub(super) replies: usize,
    /// The answer's bound: Python's `ENC_TIMEOUT_S = 300.0` (process.py:903),
    /// shrunk by a test.
    pub(super) timeout: Duration,
    /// Where the outcome goes.
    pub(super) reply: oneshot::Sender<EncodeOutcome>,
}

/// How one encode job ended (the ways out of `_encode`'s read loop,
/// process.py:930-965).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EncodeOutcome {
    /// The engine answered every owed reply: the `line[4:]` payloads (process.py:954)
    /// in order - `OK <n> <nx> <ny> <ms>` per image, or the one `OK <groups> <nx> <ny> <ms> <times>`
    /// of a video.
    Lines(Vec<String>),
    /// An `ENC ERR <why>` line aborted the batch (process.py:955-956): the `why` is
    /// the engine's own text, empty when it wrote none. The caller builds the
    /// client text ("the {what} could not be read: {why}").
    Refused(String),
    /// The engine is gone, did not answer, or the write failed: Python's
    /// `EngineDied` paths (process.py:931-932, 952-953, 958-962).
    Dead(String),
}

/// The one encode job in flight (`MV1b` slice 5): the Python caller holding the FIFO
/// and the control lines across `_encode` (process.py:930-965), the replies it has
/// collected so far, and the deadline its answer ran out against (`ENC_TIMEOUT_S`,
/// process.py:903, 948-953).
pub(super) struct PendingEnc {
    /// `image` or `video`, for the timeout text (process.py:951).
    pub(super) what: String,
    /// The reply lines the job owes (see [`EncodeCommand::replies`]).
    pub(super) replies: usize,
    /// The `ENC OK ` payloads collected so far, in order (process.py:950, 954).
    pub(super) got: Vec<String>,
    /// `_encode`'s `deadline = monotonic() + timeout`.
    pub(super) deadline: Now,
    /// Where the outcome goes.
    pub(super) reply: oneshot::Sender<EncodeOutcome>,
}

/// What the session knows about the engine and the request when it makes a request's sink.
/// Not `Copy` since `LE1b` r1a: `prompt_ids` is shared by [`std::sync::Arc`], not copied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SinkFacts {
    /// The engine's context (`Ready::max_context`).
    pub max_context: u32,
    /// The prompt's token count when the request's input is ids (`Prompt::Tokens`); 0 for a text
    /// prompt.
    pub prompt_len: u32,
    /// The prompt's token ids when the session has them: `Prompt::Tokens` today, LE4's rendered
    /// ids later; `None` for a text prompt.
    pub prompt_ids: Option<std::sync::Arc<[u32]>>,
    /// A rendered prompt's ids, filled in the background by the session (C1a round 3b); `None`
    /// for every other prompt. Run 2 wires the session's encoder; the sink reads the cell at a
    /// pass end that may continue.
    pub prompt_ids_later: Option<PromptIdsCell>,
    /// The request's own prompt is a text prompt the engine may clip (Python's `PromptText.clip`);
    /// false for ids. C1a round 3b run 2b: the sink's `first_pass` reads it - a prompt that clips
    /// keeps the request's own cap on pass 1, one that does not clip takes the plan's words and the
    /// budget's cap (`basalt @ 0db0a4faa, serve/service.py` 1910-1916).
    pub prompt_clips: bool,
    /// The engine runs a batch: the session's own `!self.solo`. Python skips the reasoning ban
    /// on a batched engine (`basalt @ 0db0a4faa, serve/service.py` 2241: one bias map serves
    /// every slot of the batch).
    pub batched: bool,
}

/// A per-request sink maker: "the wiring supplies" the sink (design decision 4) and the session
/// task asks for one per request. One sink per request, built from that request (its stop strings,
/// tools, reasoning setting, grammar) and the [`SinkFacts`] the engine and the request carry;
/// called once per request on the session task, after the request was accepted and its core
/// built, so it must not block.
pub type SinkMaker = std::sync::Arc<dyn Fn(&GenRequest, &SinkFacts) -> Box<dyn TokenSink> + Send + Sync + 'static>;

/// The session task of one live engine process: what [`Backend::generate`] hands its requests to.
///
/// [`Backend::generate`]: crate::backend::Backend::generate
#[derive(Clone)]
pub struct SessionHandle {
    tx: mpsc::UnboundedSender<SessionJob>,
    generation: u64,
    replica: u64,
}

impl SessionHandle {
    /// The handle of the task [`session_run`](super::session_run) started for this generation of
    /// this replica.
    pub(super) fn new(tx: mpsc::UnboundedSender<SessionJob>, replica: u64, generation: u64) -> Self {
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
        self.tx
            .send(SessionJob::Request(Box::new(request)))
            .map_err(|_| self.gone())
    }

    /// Hand one control-line command to the session task (R4): the answer comes back
    /// as the engine's reply, its refusal, its death - or `Busy` over live work.
    ///
    /// # Errors
    /// [`EngineError::Died`] with [`NOT_SENT`]: the task ended with its engine process.
    pub fn ctl(&self, line: String, timeout: Duration) -> Result<oneshot::Receiver<CtlOutcome>, EngineError> {
        let (reply, answered) = oneshot::channel();
        self.tx
            .send(SessionJob::Ctl(CtlCommand { line, timeout, reply }))
            .map(|()| answered)
            .map_err(|_| self.gone())
    }

    /// Hand one `ENC`/`ENCV` job to the session task (`MV1b` slice 5): the replies
    /// come back as [`EncodeOutcome::Lines`] (one payload per owed reply, in
    /// order), the engine's [`EncodeOutcome::Refused`] text, or its death. The
    /// job waits for the control lines to be free exactly as Python's `_encode`
    /// waits for the FIFO and the `ctl` lock (process.py:934-940), and answers
    /// nothing until then; a job dropped by its waiter is answered when the
    /// engine's replies land (the send fails into nothing, the pipe stays clean).
    ///
    /// # Errors
    /// [`EngineError::Died`] with [`NOT_SENT`]: the task ended with its engine process.
    pub fn encode(
        &self,
        line: String,
        what: &str,
        replies: usize,
        timeout: Duration,
    ) -> Result<oneshot::Receiver<EncodeOutcome>, EngineError> {
        let (reply, answered) = oneshot::channel();
        self.tx
            .send(SessionJob::Encode(EncodeCommand {
                line,
                what: what.to_string(),
                replies,
                timeout,
                reply,
            }))
            .map(|()| answered)
            .map_err(|_| self.gone())
    }

    /// # Errors
    /// [`EngineError::Died`] with [`NOT_SENT`]: the task ended with its engine process.
    pub(super) fn side(&self, kind: SideKind, line: String) -> Result<oneshot::Receiver<SideOutcome>, EngineError> {
        let (reply, answered) = oneshot::channel();
        self.tx
            .send(SessionJob::Side(SideCommand { kind, line, reply }))
            .map(|()| answered)
            .map_err(|_| self.gone())
    }

    /// Ask the task for its board's slot rows (R6, `Backend::slots`): the
    /// answer is the board as the task holds it, next thing it handles.
    ///
    /// # Errors
    /// [`EngineError::Died`] with [`NOT_SENT`]: the task ended with its engine process.
    pub(super) fn slots(&self) -> Result<oneshot::Receiver<SlotTable>, EngineError> {
        let (reply, answered) = oneshot::channel();
        self.tx
            .send(SessionJob::Slots(reply))
            .map(|()| answered)
            .map_err(|_| self.gone())
    }

    /// The task is gone: it ended with its engine process.
    fn gone(&self) -> EngineError {
        EngineError::Died {
            note: format!("the session task of generation {} is gone; {NOT_SENT}", self.generation),
        }
    }
}

#[cfg(test)]
mod tests;
