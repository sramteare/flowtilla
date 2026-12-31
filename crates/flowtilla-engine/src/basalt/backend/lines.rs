//! The routed engine lines and the receivers the session task (R3) will own.
//!
//! Python: the queues `ProcessEngine.restart` builds after READY
//! (`serve/engine/process.py` P441-457): `self.lines` (the control queue),
//! `self.slot_q` (one per batch slot), `self.prompt_q` and `self.trace_q`;
//! `self.info`/`self.conversation` arrive as the `INFO `/`CONV ` lines the
//! `_pump` reads (P523-541), the fatal line as the `terminate()` branch
//! (P546-554). `self.batch_progress` and `self.slot_ends` (P558-567) become
//! the two shared counters here.
//!
//! R1 only reads the control queue (the READY handshake runs through it);
//! every other receiver is handed to R3 untouched. EOF is the channel close:
//! when the reader thread ends it drops its senders, and `recv()` answers
//! `None` exactly where Python's `_pump` puts `None` in every queue
//! (P579-583).

use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use tokio::sync::mpsc::{self, UnboundedReceiver, UnboundedSender};

use super::reader::Dest;

/// One engine line as the router saw it: the line text (the `engine_line`
/// of process.py:104-106, applied by [`crate::basalt::wire::unframe`]) and
/// the destination `reader::route` gave it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RoutedLine {
    /// The framed-off line text.
    pub text: String,
    /// Where `route` says it belongs (its `progress`/`slot_end` stamps are
    /// applied to [`Lines::progress_at`]/[`Lines::slot_ends`] when routed).
    pub dest: Dest,
}

/// The line queues of one engine process: what the reader thread fans out
/// and the session task reads. Built by `start` after READY (the slot count
/// is only known then); handed out through [`LinesInbox`].
pub struct Lines {
    /// `self.lines` (process.py:441) and the control half of `_pump`
    /// (P571): the handshake read its head, R3 reads on from there.
    pub control: UnboundedReceiver<RoutedLine>,
    /// `self.slot_q` (process.py:452): one queue per batch slot, empty for
    /// a solo engine (`slot_q` false, P558-560).
    pub slots: Vec<UnboundedReceiver<RoutedLine>>,
    /// `self.prompt_q` (process.py:442): the answers to held prompts.
    pub prompt: UnboundedReceiver<RoutedLine>,
    /// The `ENC OK `/`ENC ERR ` replies (`MV1b` slice 5, reader.rs's `Dest::Enc`):
    /// Python's `_encode` reads them off `self.lines` while it holds the FIFO and
    /// the control lines (process.py:930-965); this queue is that guarantee made
    /// structural.
    pub enc: UnboundedReceiver<RoutedLine>,
    /// The `INFO ` facts after READY (process.py:523-526), as routed.
    pub info: UnboundedReceiver<RoutedLine>,
    /// The `CONV ` figures (process.py:531-541), as routed.
    pub conv: UnboundedReceiver<RoutedLine>,
    /// `self.trace_q` (process.py:443): the flight recorder's answers.
    pub trace: UnboundedReceiver<RoutedLine>,
    /// The `CACHE CLEAR` answers (`serve/engine/process_run.py::EngineRun.read_output`).
    pub cache: UnboundedReceiver<RoutedLine>,
    /// The `FATAL_PREFIXES` line that ended the engine (process.py:546-554).
    pub fatal: UnboundedReceiver<RoutedLine>,
    /// The generation of the process these queues belong to: Python's `restart` builds one
    /// fresh queue set per process (P441-457, `self.lines` at P442) under the process number it
    /// stamps at P478 (`self.gen = self.__dict__.get("gen", 0) + 1`), so a set can never be read
    /// as another generation's. The wiring drops a set that is not the live process's
    /// (fix run fb2 M7).
    pub generation: u64,
    /// `self.can_stop` (process.py:384): the READY line's `stop` flag.
    pub can_stop: bool,
    /// `self.batch_progress` (process.py:558-559): the wall clock of the
    /// last routed line in microseconds since the Unix epoch (Python's
    /// `time.monotonic`; a plain u64 stamp is enough to compare against).
    pub progress_at: Arc<AtomicU64>,
    /// `self.slot_ends` (process.py:459, 563-567): `BDONE` lines routed to
    /// a slot so far.
    pub slot_ends: Arc<AtomicU64>,
}

/// The sender half of [`Lines`], held by the reader thread. Its drop is the
/// EOF every queue sees (`_pump`'s `finally`, process.py:574-583).
pub(crate) struct Sinks {
    /// The control queue's sender (the handshake's and R3's queue).
    pub control: UnboundedSender<RoutedLine>,
    /// One sender per batch slot.
    pub slots: Vec<UnboundedSender<RoutedLine>>,
    /// The prompt queue's sender.
    pub prompt: UnboundedSender<RoutedLine>,
    /// The `ENC OK `/`ENC ERR ` replies' sender (`MV1b` slice 5).
    pub enc: UnboundedSender<RoutedLine>,
    /// The `INFO ` queue's sender.
    pub info: UnboundedSender<RoutedLine>,
    /// The `CONV ` queue's sender.
    pub conv: UnboundedSender<RoutedLine>,
    /// The trace queue's sender.
    pub trace: UnboundedSender<RoutedLine>,
    /// The cache queue's sender.
    pub cache: UnboundedSender<RoutedLine>,
    /// The fatal line's sender.
    pub fatal: UnboundedSender<RoutedLine>,
    /// The two shared counters `route` stamps.
    pub counters: Counters,
}

/// The two shared counters of one engine process.
#[derive(Clone)]
pub(crate) struct Counters {
    /// See [`Lines::progress_at`].
    pub progress_at: Arc<AtomicU64>,
    /// See [`Lines::slot_ends`].
    pub slot_ends: Arc<AtomicU64>,
}

impl Counters {
    /// Fresh counters, both zero.
    #[must_use]
    pub fn new() -> Self {
        Self {
            progress_at: Arc::new(AtomicU64::new(0)),
            slot_ends: Arc::new(AtomicU64::new(0)),
        }
    }
}

/// Builds one process's queue set: `control_slots` is the READY line's slot
/// count (`INFO batch_slots`, process.py:449). The control channel comes in
/// already built: the handshake read its head before READY. `generation` is
/// the process number the queues are born under (P478, see
/// [`Lines::generation`]).
pub(crate) fn split_lines(
    control: UnboundedReceiver<RoutedLine>,
    control_tx: &UnboundedSender<RoutedLine>,
    batch_slots: usize,
    can_stop: bool,
    generation: u64,
) -> (Lines, Sinks) {
    let (prompt_tx, prompt) = mpsc::unbounded_channel();
    let (enc_tx, enc) = mpsc::unbounded_channel();
    let (info_tx, info) = mpsc::unbounded_channel();
    let (conv_tx, conv) = mpsc::unbounded_channel();
    let (trace_tx, trace) = mpsc::unbounded_channel();
    let (cache_tx, cache) = mpsc::unbounded_channel();
    let (fatal_tx, fatal) = mpsc::unbounded_channel();
    let mut slots = Vec::with_capacity(batch_slots);
    let mut slot_tx = Vec::with_capacity(batch_slots);
    for _ in 0..batch_slots {
        let (tx, rx) = mpsc::unbounded_channel();
        slots.push(rx);
        slot_tx.push(tx);
    }
    let counters = Counters::new();
    let lines = Lines {
        control,
        slots,
        prompt,
        enc,
        info,
        conv,
        trace,
        cache,
        fatal,
        generation,
        can_stop,
        progress_at: Arc::clone(&counters.progress_at),
        slot_ends: Arc::clone(&counters.slot_ends),
    };
    let sinks = Sinks {
        control: control_tx.clone(),
        slots: slot_tx,
        prompt: prompt_tx,
        enc: enc_tx,
        info: info_tx,
        conv: conv_tx,
        trace: trace_tx,
        cache: cache_tx,
        fatal: fatal_tx,
        counters,
    };
    (lines, sinks)
}

/// One routed line applied to the sinks: the two stamps, then the queue
/// put (Python stamps and puts inside `_pump`, process.py:558-571).
pub(crate) fn deliver(text: String, routed: super::reader::Routed, sinks: &Sinks) {
    if routed.slot_end {
        sinks
            .counters
            .slot_ends
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if routed.progress {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |since| u64::try_from(since.as_micros()).unwrap_or(u64::MAX));
        sinks
            .counters
            .progress_at
            .store(now, std::sync::atomic::Ordering::Relaxed);
    }
    let dest = routed.dest;
    let line = RoutedLine {
        text,
        dest: dest.clone(),
    };
    let send = match dest {
        // The auto-flags line never reaches a queue (P521-522); the
        // console's figures have no queue of their own before R6
        // (P527-530 updates `self.console`, not a queue).
        // a `WAIT` heartbeat only stamps progress (basalt v0.12.0 serve/engine/process_run.py::EngineRun.read_output)
        Dest::Drop | Dest::Console | Dest::Wait => return,
        Dest::Info(_) => sinks.info.send(line),
        Dest::Conv => sinks.conv.send(line),
        Dest::Trace => sinks.trace.send(line),
        Dest::Cache => sinks.cache.send(line),
        Dest::Fatal => sinks.fatal.send(line),
        Dest::Prompt => sinks.prompt.send(line),
        // `MV1b` slice 5: the encode replies have their own queue (reader.rs's
        // `Dest::Enc`), so they never reach `pending_ctl` or a request's core.
        Dest::Enc => sinks.enc.send(line),
        // `route` bounds the index below the slot count, so `Slot(i)`
        // always finds its queue; the fall-back is for a hand-built dest.
        Dest::Slot(i) => match sinks.slots.get(i) {
            Some(tx) => tx.send(line),
            None => sinks.control.send(line),
        },
        Dest::Ctl => sinks.control.send(line),
    };
    // A closed queue means the receiver is gone (the backend or its session
    // task was dropped); the reader keeps reading - the owner thread and the
    // process's own end, not a stalled reader, are what a dropped backend
    // owes the child to.
    let _ = send;
}

/// The hand-off of each process's [`Lines`]: `BasaltBackend::new` answers it
/// beside the backend, `start` puts one per launched process in it, and the
/// wiring hands each to the session task that owns it (plan §6 LA4, R3).
pub struct LinesInbox(std::sync::mpsc::Receiver<Lines>);

impl LinesInbox {
    /// The next started process's queues. Never blocks: the session task's
    /// read is the channel's `recv`, this is the wiring's poll.
    ///
    /// # Errors
    /// [`std::sync::mpsc::TryRecvError::Empty`] when no `start` has reached
    /// its hand-over yet, and [`std::sync::mpsc::TryRecvError::Disconnected`]
    /// only when the backend was dropped before it ever made one.
    pub fn try_recv(&self) -> Result<Lines, std::sync::mpsc::TryRecvError> {
        self.0.try_recv()
    }
}

pub(crate) fn inbox_channel() -> (LinesInbox, std::sync::mpsc::Sender<Lines>) {
    let (tx, rx) = std::sync::mpsc::channel();
    (LinesInbox(rx), tx)
}
