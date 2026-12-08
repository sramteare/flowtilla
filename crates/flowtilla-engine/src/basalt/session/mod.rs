//! The pure session cores: [`Core`] turns engine lines into tokens, sends and one [`End`], with the clock handed
//! in as [`Now`] and never read inside (design `logs/briefs/DESIGN-session-core.md`).
//!
//! LA4's glue owns the pipes, the reader/demux, the kill, the restarts and the timers; the core owns the state
//! machines of `BASALT/serve/engine/process.py`: solo generate P2017-2163, the batch session P1417-1867, the
//! silence allowance P74-82 and the usage tally P1288-1335.

use std::time::Duration;

use super::wire::{Command, EngineLine, Last, Logprobs};

pub mod allow;
pub mod solo;
pub mod tally;

/// Monotonic time, given by the glue at every [`Core::step`] — the core never reads a clock (design API).
///
/// Python's `time.monotonic()` in seconds is here a [`Duration`]; conversions to its f64 seconds are explicit
/// where they happen (allow.rs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Now(pub Duration);

/// The request's prompt: token ids already resolved, or a text prompt the engine tokenizes itself (a GENT,
/// solo and only with INFO `text_prompt` and no embeddings — design "GENT").
#[derive(Clone, Debug, PartialEq)]
pub enum Prompt {
    /// What GEN/PROMPT send as ids (process.py:2026-2029, 1877).
    Ids(Vec<i64>),
    /// A text prompt with its byte offsets and its clip flag (prompt.py:33-42, 78-89).
    Text(TextPrompt),
}

/// A GENT/PROMPT text body and the plain spans and cuts as byte offsets into it (the glue converts prompt.py's
/// character offsets with `byte_spans`/`byte_cuts`, prompt.py:78-89; wire's [`Command::GenT`] writes them).
#[derive(Clone, Debug, PartialEq)]
pub struct TextPrompt {
    /// The raw text the engine reads, sent after the header word with no trailing newline (the design's byte
    /// trap, process.py:1877-1878, 2026-2027).
    pub body: Vec<u8>,
    /// ` plain=a:b,...` byte spans where special-token text stays text (prompt.py:38).
    pub plain: Vec<(i64, i64)>,
    /// ` cut=c,...` ascending byte offsets where tokenizing starts afresh (prompt.py:39).
    pub cuts: Vec<i64>,
    /// `clip`: `max_new` is a cap, cut to the room the context leaves (prompt.py:40).
    pub clip: bool,
}

/// One request as the API hands it to a session (the fields of a GEN/BGEN head, process.py:1451-1465,
/// 2017-2029).
#[derive(Clone, Debug, PartialEq)]
pub struct SessionSpec {
    pub prompt: Prompt,
    pub max_new: i64,
    /// The sampling words, exactly as `sampling::sampling_words` returned them: a leading space or empty
    /// (process.py:1452, 2018).
    pub keys: String,
    /// `embeddings` as the request gave them: GENI/BGENI carry the word (process.py:2018, 1660).
    pub embeddings: Option<String>,
    /// The named conversation to continue; the handle a batch admission holds its prompt under rides beside it
    /// (process.py:1455-1458).
    pub session: Option<String>,
    /// Pin the conversation to its slot even when another slot shares the head.
    pub pin_session: bool,
}

/// What READY/INFO told the server about this engine; the core reads it, never the engine (process.py:108-113,
/// 391-399).  The design's flat field list, grouped by what answered them — same fields, same meaning.
#[derive(Clone, Debug, PartialEq)]
pub struct EngineFacts {
    /// READY's `stop` word: the solo path alone may STOP mid-request (process.py:395-399; design "`can_stop`").
    pub can_stop: bool,
    /// `silence_s` in seconds, already the effective value (`0.0` waits forever, process.py:74, 2050).
    pub silence_s: f64,
    /// The INFO words that came beside the model's (process.py:108-113).
    pub info: InfoFacts,
    pub eos_ids: Vec<i64>,
    /// READY's `max_context` (process.py:395-399).
    pub max_context: i64,
    /// Whether this engine takes slots at all, and how it holds them (process.py:108-113).
    pub batch: BatchFacts,
    /// The context one slot holds; `None` when the engine takes no slots (design `EngineFacts`).
    pub slot_context: Option<i64>,
}

/// The INFO switches of a solo-capable engine (process.py:108-113; design "GENT", `EngineFacts`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InfoFacts {
    /// INFO `text_prompt`: the engine tokenizes a GENT itself (design "GENT").
    pub text_prompt: bool,
    /// INFO `solo_any_slot`: a solo may take any idle slot; else slot 0 only (design `EngineFacts`).
    pub solo_any_slot: bool,
    pub slot0_solo: bool,
}

/// The INFO switches of slot handling (process.py:108-113).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchFacts {
    pub continuous: bool,
    pub slot_cache: bool,
    /// BYIELD is only honoured with a media prefill (design "Embeddings", "BYIELD").
    pub prefill_yield_media: bool,
}

/// A read-progress note the engine's line carried (process.py:274-284, 286-292); LA4 maps it to the request's
/// progress display.
#[derive(Clone, Debug, PartialEq)]
pub enum ReadNote {
    /// A `PP`/`PL` position: `read` tokens of `total`, `ms` when the line carried it (process.py:274-284).
    Read { read: i64, total: i64, ms: Option<f64> },
    /// A `RESUME <n>`: prompt tokens this request does not read again (process.py:286-292).
    Cached { n: i64 },
}

/// One thing that happened to a session.
#[derive(Clone, Debug, PartialEq)]
pub enum Input {
    /// A line from the control channel of a GEN/BGEN (process.py:1070-1176).
    Ctl(EngineLine),
    /// A line from a slot the session claimed (process.py:1763-1786).
    Slot(EngineLine),
    /// A line answering a held prompt's PROMPT/PMATCH (process.py:1883-1938).
    Prompt(EngineLine),
    /// The engine's stdout ended (process.py:2136, 1158).
    Eof,
    /// The glue's timer woke up: check the deadline and the heartbeat (design "Timers").
    Tick,
    /// The consumer cancelled (the cancel events, process.py:2069-2071, 1101-1106).
    Cancel,
    /// The consumer will leave after the current step (`stop_soon`, process.py:2054-2061, 1079-1081).
    StopSoon,
    /// The HTTP consumer is gone (process.py:2156-2163, 1210-1214).
    ConsumerLeft,
    /// The [`SlotBoard`] changed under the session: take another look at room and fairness.
    BoardChanged,
}

/// One thing the core asks of the world; the core emits and never acts (design "LA4's glue owns").
#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// Write this to the engine's stdin.
    Send(Command),
    /// One decoded token; `logprobs` is the `P` line ahead of the `T` it came with, if any (process.py:1096-1106).
    Token { id: i64, logprobs: Option<Logprobs> },
    /// The 10 s heartbeat of a read that says nothing (process.py:2077-2079).
    Heartbeat,
    /// A read-progress note (the [`ReadNote`] variants).
    Progress(ReadNote),
    /// The session says the engine goes; the glue kills and restarts it (design "the core emits the silent error
    /// plus `KillEngine`").
    KillEngine { reason: String },
    /// The request is over: exactly one per session, and no [`Output::Token`] after it (invariant 1).
    End(End),
}

/// The end of a session: the engine's final line, or the failure that ended the request.
#[derive(Clone, Debug, PartialEq)]
pub enum End {
    /// A `DONE`/`BDONE` ended it; `last` is the tally's, run across engine runs (tally.rs).
    Done {
        last: Last,
    },
    Error(SessionError),
}

/// Why a session ended without a `DONE`.
#[derive(Clone, Debug, PartialEq)]
pub enum SessionError {
    /// A `REQUEST_ERRS` `ERR`: the request's fault, an HTTP 400 (process.py:203-209).
    Request {
        /// `split_err(err).2` — the message an HTTP 400 carries (process.py:207-209).
        message: String,
        /// The ERR text as the engine wrote it (`line[4:]`, process.py:2132): LA4's glue needs it for
        /// `PromptText.explain` on the text path (P2132).
        raw: String,
    },
    /// Any other `ERR` (process.py:209: `EngineError`); the drain's `ERR` ends quietly and is not this.
    Engine {
        /// `split_err(err).2` (process.py:207-209).
        message: String,
        /// The ERR text, as [`SessionError::Request`] (P2132).
        raw: String,
    },
    /// The silence allowance ran out: no STOP, no drain, and the engine is doomed (P2064-2068, 1083-1086;
    /// invariant 5).  The drain's expired window is this too, with the drain message (P2148-2156).
    Silent(String),
    /// The process died mid-request (P2136, `Died`, process.py:218-222).
    Died,
    /// A `context_no_room` `ERR`: `prompt` tokens do not fit a `context` window (prompt.py:16-20, process.py:8).
    NoRoom { prompt: i64, context: i64 },
}

/// `self.last` as `_parse_done` leaves it (process.py:752-766): the wire's parsed `DONE` fields in the
/// places [`super::wire::parse_done`] puts them (`read_n` under its `Last` name, `prompt_read`).
pub(crate) fn last_of_done(d: &super::wire::Done) -> Last {
    Last {
        generated: Some(d.generated),
        prompt_tokens: Some(d.prompt_tokens),
        drafts_accepted: d.draft_acc,
        drafts_offered: d.draft_off,
        reused: d.reused,
        hits: d.hits,
        lookups: d.lookups,
        file_reads: d.file_reads,
        prompt_read: d.read_n,
        offloaded: d.offloaded,
        windows: d.windows,
        prompt_ms: Some(d.prompt_ms),
        decode_ms: Some(d.decode_ms),
        finish: Some(d.finish.clone()),
    }
}

/// The ERR text as the engine wrote it (`line[4:].strip()`, P2132 — what `PromptText.explain` gets):
/// plain errors keep their message verbatim (`split_err` leaves those texts alone, errors.py:20-24);
/// a coded one is rebuilt in the canonical `code key=N ...: message` form of errors.py:6, the parser
/// having dropped the original spacing.
pub(crate) fn raw_err_text(e: &super::wire::EngineErr) -> String {
    match &e.code {
        None => e.message.clone(),
        Some(code) => {
            let mut raw = code.clone();
            for (k, v) in &e.fields {
                raw.push(' ');
                raw.push_str(k);
                raw.push('=');
                raw.push_str(&v.to_string());
            }
            raw.push_str(": ");
            raw.push_str(&e.message);
            raw
        }
    }
}

/// The engine's shared slot state, one per engine process, driven by LA4's single engine task (design
/// "SlotBoard"): `busy`/`held`/`epoch`/`owner`/`used`/`cancelled`, `waiting`/`wait_lens`, `ctl_holder`,
/// `ctl_epoch`, `admitting`, `slot_ends`, `progress_at`, `gen` and the admission queue.  Run 3 (board.rs)
/// fills this in.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SlotBoard {}

/// A session's pure state machine: hand it every [`Input`] with the current [`Now`], and it fills `out`.
///
/// The core never reads a clock, a pipe or a thread: `deadline()` tells the glue when to wake it with
/// [`Input::Tick`] (invariant 5: never later than the real expiry, and `now >= deadline()` means the next step
/// must see the expiry).
pub trait Core {
    /// Feed one input; append everything the core asks for to `out`.
    fn step(&mut self, now: Now, input: Input, board: &mut SlotBoard, out: &mut Vec<Output>);
    /// When the core must see a [`Input::Tick`]: a silence deadline or a heartbeat; `None` sleeps forever.
    fn deadline(&self) -> Option<Now>;
    /// True once the drain is over and exactly one [`End`] was emitted (invariant 1).
    fn finished(&self) -> bool;
}
