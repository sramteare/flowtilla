//! The pure session cores: [`Core`] turns engine lines into tokens, sends and one [`End`], with the clock handed
//! in as [`Now`] and never read inside (design `logs/briefs/DESIGN-session-core.md`).
//!
//! LA4's glue owns the pipes, the reader/demux, the kill, the restarts and the timers; the core owns the state
//! machines of `BASALT/serve/engine/process.py`: solo generate P2017-2163, the batch session P1417-1867, the
//! silence allowance P74-82 and the usage tally P1288-1335.

use std::time::Duration;

use super::wire::{Command, EngineLine, Last, Logprobs};

pub mod allow;
pub mod batch;
mod batch_admit;
mod batch_admit_send;
mod batch_back;
mod batch_end;
mod batch_meet;
mod batch_release;
mod batch_slot;
mod batch_solo;
pub mod board;
pub mod ctl;
pub mod drain;
pub mod err_kind;
mod ordering;
pub mod solo;
pub mod tally;
pub mod text_prompt;

pub(super) use ordering::first_max;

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
    /// `stamps["last_slot"]` from this request's previous pass (process_slots.py:408-412),
    /// resolved by [`SlotBoard::slot_hint`] at the solo/admission picks; `None` on a
    /// request's first pass. The pass loop sets it from the previous pass's stamp.
    pub last_slot: Option<SlotStamp>,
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
    /// The last context a READY ever named - Python's `known_ctx`, which
    /// "survives a failed restart" (process.py P436: `start` resets
    /// `max_context` to 0 and leaves `known_ctx` alone, and a READY with a
    /// context > 0 writes both). A task's facts are one READY's snapshot, so
    /// the two read the same figure here; the field exists for the fallback
    /// chain Python's `_fit`/`_prepare_text` run (`ctx <= 0` -> `known_ctx` ->
    /// only then the starting 503) and for a future live-facts publish.
    pub known_ctx: i64,
    /// Whether this engine takes slots at all, and how it holds them (process.py:108-113).
    pub batch: BatchFacts,
    /// The context one slot holds; `None` when the engine takes no slots (design `EngineFacts`).
    pub slot_context: Option<i64>,
    /// The engine's generation (process.py: a restart bumps it; `slot_epoch` resets
    /// with it): the backend task's generation, stamped into a batch core's `gen`
    /// so `stamp_slot`/`slot_hint` compare against the current engine, not the
    /// incoming stamp's own generation. `0` for cores built without a task.
    pub generation: i64,
}

/// The INFO switches of a solo-capable engine (process.py:108-113; design "GENT", `EngineFacts`).
#[derive(Clone, Debug, Default, PartialEq)]
#[allow(clippy::struct_excessive_bools)] // each switch is its own INFO word, not a state
pub struct InfoFacts {
    /// INFO `text_prompt`: the engine tokenizes a GENT itself (design "GENT").
    pub text_prompt: bool,
    /// INFO `solo_any_slot`: a solo may take any idle slot; else slot 0 only (design `EngineFacts`).
    pub solo_any_slot: bool,
    pub slot0_solo: bool,
    /// The wire profile allows `PMATCH` entries ending `:turn` (V010 only):
    /// on a profile without it a `:turn` entry is malformed.
    pub pmatch_turn: bool,
    /// INFO `media_cache=1`: the engine advertised a media cache. An INFO
    /// fact, not a version fact — present on every profile.
    pub media_cache: bool,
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
    /// A slot-choice note (`slot_choice_note`, process_slots.py:425-447): why the picked
    /// slot holds less of the prompt than another eligible slot. The glue logs it; it is
    /// not a request's own output.
    Note(String),
    /// A read-progress note (the [`ReadNote`] variants).
    Progress(ReadNote),
    /// The engine counted the prompt (TG1b-2): a solo GENT's `PT <n> <max_new>` (process.py:2084-2089) or a
    /// held prompt's `PROMPT <handle> <n>` reply (process.py:1896-1905), and - a request that carries no such
    /// line at all - the request's own token count when it starts. The glue turns `n` into
    /// [`Producer::counted`](crate::generate::Producer::counted): the count carries the prompt's own count and
    /// nothing else, the engine's cut of the answer is not part of it (TG1b-2).
    Counted {
        /// What the engine counted the prompt to be.
        n: i64,
    },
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
    /// `request_err`'s `ContextOverflow` (`process_lines.py` 162-166): a coded
    /// `context_overflow` with `prompt` + `context` + `max_new`, or a
    /// `context_no_room` with `prompt` + `context` (then `max_new` is `None`).
    /// The counts ride with it so the Messages route can answer with
    /// Python's `anthropic_text()` (prompt.py 24-29); `message` is the text
    /// the other routes answer with - `shown` when a text prompt explained
    /// the ERR, else the engine's message.
    ContextOverflow {
        /// The prompt's token count, from the ERR's `prompt=` field.
        prompt: i64,
        /// The context window, from the ERR's `context=` field.
        context: i64,
        /// The answer cap, from the ERR's `max_new=` field; `None` for a
        /// `context_no_room` ERR, which carries no such field.
        max_new: Option<i64>,
        /// The text the client sees on the non-Anthropic routes.
        message: String,
        /// The ERR text as the engine wrote it (`line[4:]`).
        raw: String,
    },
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

/// One slot's folded `meet` value: the prompt tokens its held conversation covers, and
/// whether the reply marked it with `:turn` (a partial match keeping the slot's latest
/// turn checkpoint). The turn flag rides in the slot's own value, not a parallel list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct SlotMatch {
    pub matched: i64,
    pub turn: bool,
}

/// `stamp_slot`'s `stamps["last_slot"]` (process_slots.py:408-412): the slot a request's
/// pass ended in, the engine generation then, and the slot's epoch after the pass's
/// `_hold` — [`SlotBoard::slot_hint`] trusts it only while all three still hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotStamp {
    pub slot: usize,
    pub gen: i64,
    pub epoch: i64,
}

/// The engine's shared slot state, one per engine process, driven by LA4's single engine task
/// (design "SlotBoard"): the tables of `BASALT/serve/engine/process.py` P449-476 — `busy`/`held`/
/// `epoch`/`owner`/`used`/`cancelled`/`thread` per slot, `waiting`/`wait_lens`/`ctl_holder`/
/// `ctl_epoch`/`admitting`/`slot_ends`/`progress_at` and the admission queue engine-wide.  Plain
/// data (this file is the types), and public like Python's attributes: the engine task moves
/// `busy`/`used`/`slot_ends`/`progress_at` as the engine's lines arrive, exactly as Python
/// assigns `self.slot_busy[b] = ...`.  Wall times (`slot_used`, Python `time.time()`) and the
/// monotonic `progress_at` come in as values: the board never reads a clock, a lock or a pipe.
/// The steps over the data — `pick_slot`, the control-line fairness, the held counts, the
/// admission order — are the [`board`] ports.  Python's `threading.Lock` for the control lines is
/// `ctl_free`; [`SlotBoard::try_take`] and [`SlotBoard::release_control`] hand it over.
#[derive(Clone, Debug, PartialEq)]
pub struct SlotBoard {
    /// `self.batch`: the slots the engine actually runs (P447).
    pub batch: usize,
    pub busy: Vec<bool>,
    pub held: Vec<i64>,
    pub epoch: Vec<i64>,
    pub owner: Vec<Option<String>>,
    /// `slot_used`: the wall seconds of Python's `time.time()` (P455).
    pub used: Vec<f64>,
    pub cancelled: Vec<bool>,
    /// `slot_drafts` (P218, P1267-1270): per slot the `(accepted, offered)` draft counts of
    /// its last `BDONE`, `(None, None)` when it did not carry them.
    pub drafts: Vec<(Option<i64>, Option<i64>)>,
    /// Python's `slot_thread` (P467, 2003): here the owning session's id.
    pub thread: Vec<Option<u64>>,
    pub waiting: i64,
    pub wait_lens: Vec<WaitEntry>,
    pub next_wait: u64,
    pub ctl_free: bool,
    pub ctl_holder: Option<String>,
    pub ctl_epoch: i64,
    pub admitting: i64,
    /// `slot_ends`: the BDONE lines so far, the `ends` figure the room waiters compare against
    /// (P459, 567).
    pub slot_ends: u64,
    /// `batch_progress` (P460, 560): the batch silence runs from `max(heard, progress_at)`
    /// (P1088, P1757).
    pub progress_at: Option<Now>,
    pub admission: AdmissionQueue,
}

impl Default for SlotBoard {
    fn default() -> Self {
        Self::new(0)
    }
}

impl SlotBoard {
    /// The tables for an engine running `batch` slots: `slot_order` is `list(range(batch))`
    /// (P450) and everything starts idle, free and at zero (P451-476).
    #[must_use]
    pub fn new(batch: usize) -> Self {
        Self {
            batch,
            busy: vec![false; batch],
            held: vec![0i64; batch],
            epoch: vec![0i64; batch],
            owner: vec![None; batch],
            used: vec![0.0; batch],
            cancelled: vec![false; batch],
            drafts: vec![(None, None); batch],
            thread: vec![None; batch],
            waiting: 0,
            wait_lens: Vec::new(),
            next_wait: 0,
            ctl_free: true,
            ctl_holder: None,
            ctl_epoch: 0,
            admitting: 0,
            slot_ends: 0,
            progress_at: None,
            admission: AdmissionQueue::default(),
        }
    }
}

/// One `wait_lens` entry: `[plen]` plus the session for `ctl_holder` (P1349, 1386); the id is
/// Python's entry-identity (`e is not entry`, P1364) made a number.
#[derive(Clone, Debug, PartialEq)]
pub struct WaitEntry {
    pub id: u64,
    pub plen: i64,
    pub session: Option<String>,
}

/// A request's place in the line for KV room: ordered by arrival, `ends` the slot-end count at
/// its last ask (`RoomWaiter`, slots.py:14-20).
#[derive(Clone, Copy, Debug, PartialEq)]
struct RoomWaiter {
    arrival: u64,
    ends: Option<u64>,
}

/// A prompt sharing at least this many tokens with an idle slot's conversation goes to that slot
/// rather than an empty one, though it does not continue all the slot holds (`SHARED_HEAD_MIN`,
/// process.py:81-84).
pub const SHARED_HEAD_MIN: i64 = 1024;

/// The one text a reply the wire reader recognised by its word but could not read starts with: every
/// site that builds such an error prefixes it (the five are `board.rs`, `batch.rs`, `batch_admit.rs`
/// and `batch_meet.rs` twice), and the backend counts a `malformed` when the text reaches it
/// (EU2 step B). The text is Python's `EngineError` wording (`process_slots.py:324-325`).
pub(crate) const NOT_UNDERSTOOD: &str = "the engine's reply to a prompt was not understood";

/// Times a request alone in a slot returns to the solo path (`SOLO_AGAIN_MAX`, P1396).
pub const SOLO_AGAIN_MAX: i64 = 2;
/// ... and only with this many tokens still allowed (`SOLO_AGAIN_MIN_LEFT`, P1397).
pub const SOLO_AGAIN_MIN_LEFT: i64 = 32;

/// A place in the line for the control lines, as handed back by [`SlotBoard::enter_waiting`]:
/// Python's `entry` list in `wait_lens`, identified by a number (P1349-1351).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WaitTicket(u64);

/// What one turn at the control lines came to ([`SlotBoard::try_take`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TakeResult {
    /// The lines are this request's now: the ticket is spent, `admitting` and `ctl_epoch` moved
    /// (P1366-1368 and the acquired half of the `finally`, P1379-1387).
    Taken,
    /// Not this turn: held lines, an older or much shorter one goes first, the engine is gone or
    /// the ticket is spent — nothing changed (P1352-1378).
    NotYet,
}

/// Requests waiting for a free slot, oldest first — the port of `AdmissionQueue` (slots.py:22-74,
/// vLLM's FCFS: no request passes an older one). The tickets (`join`) and the arrival numbers
/// (`arrive`) are this queue's own counters, standing in for Python's `itertools.count`; the
/// steps are the [`board`] impl.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct AdmissionQueue {
    waiters: Vec<u64>,
    next_ticket: u64,
    room: Vec<RoomWaiter>,
    next_arrival: u64,
}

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
    /// The `stamps["last_slot"]` this pass stamped (process_slots.py:408-412), for the
    /// glue to carry into the request's next pass; `None` for a core that keeps none.
    /// Read-only, like [`Core::window_stats`].
    #[must_use]
    fn last_slot(&self) -> Option<SlotStamp> {
        None
    }
    /// The draft windows this request read and the tokens those windows delivered, the run in
    /// progress (process.py:244-250 `_count_window`/`window_stats`, read at P1779): `(0, 0)` for a
    /// core that keeps no window counter (TG1b-2). Read-only - the glue snapshots it at every
    /// delivered token - and never an [`Output`]: Python's counter is the service's status figure.
    #[must_use]
    fn window_stats(&self) -> (i64, i64) {
        (0, 0)
    }
}
