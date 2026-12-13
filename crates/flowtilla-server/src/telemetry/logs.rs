//! The log ring and the engine-log tail: `LogBuffer` of basalt @ 0db0a4faa
//! `serve/util/logbuf.py` and the level readers of `serve/util/loglevel.py`,
//! plus the `tail_file` of logbuf.py 141-172 and a `tracing` layer that only
//! SENDS lines to a caller-supplied sink.
//!
//! The ring is a task, not a struct with interior locking: one owner spawns
//! it and every other holder - the hub, the tail task, the routes - reaches
//! it only through the bounded command channel it holds, so nothing shares
//! mutable state and nothing locks (the Python's `threading.Lock`, logbuf.py
//! 21, has no counterpart here).

use std::collections::HashMap;
use std::collections::VecDeque;
use std::fmt::Write as _;
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::sync::{mpsc, oneshot};

use tracing::Subscriber;
use tracing_subscriber::layer::{Context, Layer};

/// The ring's line count (basalt @ 0db0a4faa `serve/util/logbuf.py` 13).
pub const CAPACITY: usize = 2000;

/// The longest line kept, in CHARACTERS - Python slices strings, not bytes
/// (`serve/util/logbuf.py` 14, 37).
pub const MAX_LINE: usize = 2000;

/// The prefix the server puts on its own lines, dropped AFTER the level was
/// read (`serve/util/logbuf.py` 16, 42).
pub const SERVER_PREFIX: &str = "[server] ";

/// Lines `/api/logs` returns to a client with none (`serve/service.py` 77).
pub const LOG_FIRST_LINES: i64 = 300;

/// The maximum of one `/api/logs` answer (`serve/service.py` 78).
pub const LOG_MAX_LINES: i64 = 500;

/// The bound of concurrent `/api/logs/stream` clients: the Python's
/// `threading.BoundedSemaphore(8)` (`serve/util/logbuf.py` 26).
pub const MAX_LOG_STREAMS: usize = 8;

/// How often the engine-log tail looks at its file
/// (`tail_file`'s `poll_s`, basalt @ 0db0a4faa `serve/util/logbuf.py` 141:
/// `poll_s: float = 0.25`). The server's own tail thread is started with no
/// `poll_s` (`serve/server.py` 482-485), so it runs on this default.
pub const ENGINE_TAIL_POLL: Duration = Duration::from_millis(250);

/// The bound of the ring's command channel. `add` and the two reads queue
/// onto a bounded `mpsc` channel served by the ring task, so a log burst
/// that outruns the task drops instead of growing without bound; `add`
/// counts what it drops ([`LogRing::dropped`]). The Python ring is a plain
/// `deque` under a lock (`serve/util/logbuf.py` 21) and has no such bound -
/// this is the async task model's backpressure, sized to buffer a ring-full
/// of single-line adds plus the handful of readers ([`MAX_LOG_STREAMS`]).
pub const CMD_CHANNEL_CAPACITY: usize = 2048;

/// The level a line read (`serve/util/loglevel.py` 21: `INFO, WARN, ERR =
/// "info", "warn", "err"`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Level {
    /// Plain.
    Info,
    /// A `warning` marker.
    Warn,
    /// An `error` marker, or a Python traceback.
    Err,
}

impl Level {
    /// Python's name for the level (the `lvl` figure of an entry).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Err => "err",
        }
    }
}

/// One line of the ring, with Python's entry keys `{id, t, src, lvl, msg}`
/// (`serve/util/logbuf.py` 41-42).
#[derive(Clone, Debug)]
pub struct LogEntry {
    /// The rising id.
    pub id: i64,
    /// The timestamp of the `add` that made the line.
    pub t: f64,
    /// The source it came from.
    pub src: String,
    /// The level read from its marker.
    pub lvl: Level,
    /// The text, ANSI-stripped, cut, without the `[server] ` prefix.
    pub msg: String,
}

impl LogEntry {
    /// The entry as the Python's dict, keys in Python's order.
    #[must_use]
    pub fn to_value(&self) -> serde_json::Value {
        serde_json::json!({"id": self.id, "t": self.t, "src": self.src, "lvl": self.lvl.as_str(),
                           "msg": self.msg})
    }
}

/// What `LogBuffer.snapshot` returns (`serve/util/logbuf.py` 58-62), keys in
/// Python's order: `{lines, last, next, instance_id, reset, dropped}`.
#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    /// The page.
    pub lines: Vec<LogEntry>,
    /// The newest id of the ring.
    pub last: i64,
    /// The last id of the page, or `last` when the page is empty.
    pub next: i64,
    /// The instance this server started as.
    pub instance_id: String,
    /// The caller's cursor or instance is from another life of the server.
    pub reset: bool,
    /// The caller's cursor sits below the oldest line the ring still has.
    pub dropped: bool,
}

impl Snapshot {
    /// The snapshot as the Python's dict, keys in Python's order.
    #[must_use]
    pub fn to_value(&self) -> serde_json::Value {
        serde_json::json!({"lines": self.lines.iter().map(LogEntry::to_value).collect::<Vec<_>>(),
                           "last": self.last, "next": self.next, "instance_id": self.instance_id,
                           "reset": self.reset, "dropped": self.dropped})
    }
}

/// What happened when [`LogRing::snapshot_reply`] asked the ring task for a
/// snapshot. A FULL command channel is the async ring's backpressure - the
/// ring task drains it - so a caller that can wait asks again; only a GONE
/// ring task (`Closed`) is the end of a conversation. A burst larger than
/// [`CMD_CHANNEL_CAPACITY`] must not end a log stream: the Python's loop runs
/// until `log_stop` whatever the load (basalt @ 0db0a4faa
/// `serve/api/logs.py` 25-41).
pub enum SnapshotReply {
    /// The read is queued; the receiver carries the answer.
    Queued(oneshot::Receiver<Snapshot>),
    /// The bounded command channel is full ([`CMD_CHANNEL_CAPACITY`]): the
    /// ring task drains it, so ask again - this is not the end of a stream.
    Full,
    /// The ring task is gone.
    Closed,
}

/// One request to the task that owns the ring state. `add` is fire and
/// forget (Python's `add` hands back the entry it kept; no caller reads
/// it); the two reads are answered through the `reply`.
enum RingCmd {
    Add {
        source: String,
        text: String,
        now: f64,
    },
    Since {
        after: i64,
        limit: usize,
        reply: oneshot::Sender<(Vec<LogEntry>, i64)>,
    },
    Snapshot {
        after: Option<i64>,
        limit: usize,
        instance: Option<String>,
        reply: oneshot::Sender<Snapshot>,
    },
}

/// The state of `logbuf.py` 21-26. Owned outright by the ring task - the
/// workspace bans shared-memory locks (clippy.toml), so nothing here is
/// ever behind a lock.
struct RingState {
    lines: VecDeque<LogEntry>,
    last: i64,
    readers: HashMap<String, LevelReader>,
}

/// The ring of the last [`CAPACITY`] lines with rising ids
/// (`serve/util/logbuf.py` 19-63). One task owns the state - run the
/// [`RingTask`] beside [`LogRing::new`]; every other task holds only this
/// handle. `add` queues and returns without blocking (a tracing layer
/// calls it from wherever its event was recorded), and a read queues
/// behind the adds it must see: the command channel is FIFO, so the reply
/// answers from exactly the state every earlier `add` of the same caller
/// left behind.
pub struct LogRing {
    cmd: mpsc::Sender<RingCmd>,
    dropped: AtomicU64,
}

/// The task half of a [`LogRing`]: `tokio::spawn(task.run())` serves the
/// ring until every handle is dropped.
pub struct RingTask {
    rx: mpsc::Receiver<RingCmd>,
    instance_id: String,
}

impl LogRing {
    /// A ring with a fresh random instance id, and the task to run it.
    #[must_use]
    pub fn new() -> (Arc<Self>, RingTask) {
        Self::with_instance(random_hex())
    }

    /// A ring whose `instance_id` is given (tests; the Python assigns
    /// `uuid.uuid4().hex` at logbuf.py 24).
    #[must_use]
    pub fn with_instance(instance_id: impl Into<String>) -> (Arc<Self>, RingTask) {
        let (cmd, rx) = mpsc::channel(CMD_CHANNEL_CAPACITY);
        (
            Arc::new(Self {
                cmd,
                dropped: AtomicU64::new(0),
            }),
            RingTask {
                rx,
                instance_id: instance_id.into(),
            },
        )
    }

    /// Add each non-empty line of `text` from source `src`
    /// (`serve/util/logbuf.py` 30-42): ANSI codes removed, `str.splitlines`
    /// splits, lines right-stripped and cut to [`MAX_LINE`] CHARACTERS, the
    /// level read through the per-source [`LevelReader`], the `[server] `
    /// prefix dropped AFTER that. `now` is the timestamp (Python: the
    /// `round(time.time(), 3)` of the whole call, shared by its lines).
    /// Queues onto the ring task and returns; see [`LogRing::add_line`]
    /// for the work done when the task picks it up. The channel is bounded
    /// ([`CMD_CHANNEL_CAPACITY`]) and this never blocks: a command that does
    /// not fit is dropped and counted ([`LogRing::dropped`]), because the
    /// tracing layer calls this from wherever its event was recorded.
    pub fn add(&self, src: &str, text: &str, now: f64) {
        let cmd = RingCmd::Add {
            source: src.to_string(),
            text: text.to_string(),
            // logbuf.py 32: the entry's `t` is `round(time.time(), 3)`.
            now: py_round3(now),
        };
        match self.cmd.try_send(cmd) {
            Err(mpsc::error::TrySendError::Full(_)) => {
                self.dropped.fetch_add(1, Ordering::Relaxed);
            }
            // Ok: queued. Closed: the ring task is gone, nothing left to queue.
            Ok(()) | Err(mpsc::error::TrySendError::Closed(_)) => {}
        }
    }

    /// [`LogRing::add`] for a caller that runs on tokio's blocking pool
    /// (the tail): a command that does not fit the bounded channel WAITS
    /// for room instead of being dropped, so a large append loses nothing -
    /// the Python's `add` appends under its lock and keeps every line
    /// (logbuf.py 30-42). The dropping `try_send` of [`LogRing::add`]
    /// exists only because the tracing layer calls it from wherever its
    /// event was recorded and may not block there; a blocking-pool caller
    /// has no such constraint. Panics on a runtime worker thread (tokio's
    /// `blocking_send` rule): call it only from a blocking context, as the
    /// tail's `spawn_blocking` passes do. A gone ring task answers as
    /// `add`'s `Closed` arm: nothing left to queue.
    pub fn add_blocking(&self, src: &str, text: &str, now: f64) {
        let cmd = RingCmd::Add {
            source: src.to_string(),
            text: text.to_string(),
            now: py_round3(now),
        };
        let _ = self.cmd.blocking_send(cmd);
    }

    /// The `add` commands dropped because the command channel was full
    /// ([`CMD_CHANNEL_CAPACITY`]) - the backpressure of the async ring, with
    /// no Python counterpart. Distinct from `Snapshot::dropped`, which
    /// reports a cursor that fell behind the ring's own line overflow.
    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Test hook, not API: the commands waiting in the ring task's channel, sent but not yet taken (the channel's capacity less its free permits).
    /// For tests that must order a send before an event.
    #[doc(hidden)]
    #[must_use]
    pub fn queued_commands(&self) -> usize {
        self.cmd.max_capacity() - self.cmd.capacity()
    }

    /// The ring as a [`LineSink`]: every line the sink is handed is added from
    /// its own source with this instant's stamp - the Python's `add` reads
    /// `time.time()` itself (`serve/util/logbuf.py` 32), so no caller stamps a
    /// line. This is the `"srv"` tee of `serve/server.py` 609-611: the
    /// server's own output reaches the ring as well as the console.
    #[must_use]
    pub fn sink(self: &Arc<Self>) -> LineSink {
        let ring = Arc::clone(self);
        Arc::new(move |line: LogLine| ring.add(line.src, &line.text, unix_now()))
    }

    /// The queued work of [`LogRing::add`], run by the ring task.
    fn add_line(state: &mut RingState, src: &str, text: &str, now: f64) {
        for raw in splitlines(&strip_ansi(text)) {
            let cut: String = raw.trim_end_matches(py_isspace).chars().take(MAX_LINE).collect();
            if cut.chars().all(py_isspace) {
                continue;
            }
            let lvl = state.readers.entry(src.to_string()).or_default().read(&cut);
            state.last += 1;
            let id = state.last;
            if state.lines.len() == CAPACITY {
                state.lines.pop_front();
            }
            state.lines.push_back(LogEntry {
                id,
                t: now,
                src: src.to_string(),
                lvl,
                msg: cut.strip_prefix(SERVER_PREFIX).unwrap_or(&cut).to_string(),
            });
        }
    }

    /// The newest `limit` lines above `after`, oldest first, and the newest
    /// id (`serve/util/logbuf.py` 44-49). Awaits the ring task; an empty
    /// answer when that task is gone.
    pub async fn since(&self, after: i64, limit: usize) -> (Vec<LogEntry>, i64) {
        let (reply, answer) = oneshot::channel();
        // The channel is bounded: this waits for room rather than dropping a
        // read (the ring task drains it); a gone task errors and answers the
        // default below.
        let _ = self.cmd.send(RingCmd::Since { after, limit, reply }).await;
        answer.await.unwrap_or_default()
    }

    fn since_lines(state: &RingState, after: i64, limit: usize) -> (Vec<LogEntry>, i64) {
        let fresh: Vec<&LogEntry> = state.lines.iter().filter(|x| x.id > after).collect();
        let lines = if limit > 0 {
            &fresh[fresh.len().saturating_sub(limit)..]
        } else {
            &[]
        };
        (lines.iter().map(|x| (*x).clone()).collect(), state.last)
    }

    /// The stream cursor read (`serve/util/logbuf.py` 51-63): page forward
    /// without skipping lines, detect restarts (`reset`) and ring overflow
    /// (`dropped`). Awaits the ring task with a lossless `send` - a full
    /// command channel waits for room, as [`LogRing::since`] does - so a
    /// burst never answers a made-up default; the default remains only for a
    /// ring task that is gone.
    pub async fn snapshot(&self, after: Option<i64>, limit: usize, instance: Option<&str>) -> Snapshot {
        let (reply, answer) = oneshot::channel();
        let _ = self
            .cmd
            .send(RingCmd::Snapshot {
                after,
                limit,
                instance: instance.map(str::to_string),
                reply,
            })
            .await;
        answer.await.unwrap_or_default()
    }

    /// [`LogRing::snapshot`] answered through a `oneshot` instead of an
    /// `await`, so the synchronous body of a log client can ask without
    /// holding anything across awaits. The two failures are told apart:
    /// [`SnapshotReply::Full`] (the bounded command channel is full - the
    /// ring task drains it, so a caller that can wait asks again) and
    /// [`SnapshotReply::Closed`] (the ring task is gone - the end).
    pub fn snapshot_reply(&self, after: Option<i64>, limit: usize, instance: Option<&str>) -> SnapshotReply {
        let (reply, answer) = oneshot::channel();
        match self.cmd.try_send(RingCmd::Snapshot {
            after,
            limit,
            instance: instance.map(str::to_string),
            reply,
        }) {
            Ok(()) => SnapshotReply::Queued(answer),
            Err(mpsc::error::TrySendError::Full(_)) => SnapshotReply::Full,
            Err(mpsc::error::TrySendError::Closed(_)) => SnapshotReply::Closed,
        }
    }

    fn snapshot_of(
        state: &RingState,
        instance_id: &str,
        mut after: Option<i64>,
        limit: usize,
        instance: Option<&str>,
    ) -> Snapshot {
        let reset = (instance.is_some() && instance != Some(instance_id)) || after.is_some_and(|a| a > state.last);
        if reset {
            after = None;
        }
        let dropped = after.is_some_and(|a| state.lines.front().is_some_and(|first| a < first.id - 1));
        let lines: Vec<LogEntry> = match after {
            // Python's `lines[-limit:]`: `-0` is 0, so a limit of 0 with no
            // cursor is the WHOLE ring, while `since` guards with
            // `if limit > 0` and returns nothing (logbuf.py 49 vs 59).
            None if limit == 0 => state.lines.iter().cloned().collect(),
            None => state.lines.iter().rev().take(limit).rev().cloned().collect(),
            Some(a) => state.lines.iter().filter(|x| x.id > a).take(limit).cloned().collect(),
        };
        let next = lines.last().map_or(state.last, |x| x.id);
        Snapshot {
            lines,
            last: state.last,
            next,
            instance_id: instance_id.to_string(),
            reset,
            dropped,
        }
    }
}

impl RingTask {
    /// Serve the ring until every [`LogRing`] handle is dropped.
    pub async fn run(mut self) {
        let mut state = RingState {
            lines: VecDeque::new(),
            last: 0,
            readers: HashMap::new(),
        };
        while let Some(cmd) = self.rx.recv().await {
            match cmd {
                RingCmd::Add { source, text, now } => {
                    LogRing::add_line(&mut state, &source, &text, now);
                }
                RingCmd::Since { after, limit, reply } => {
                    let _ = reply.send(LogRing::since_lines(&state, after, limit));
                }
                RingCmd::Snapshot {
                    after,
                    limit,
                    instance,
                    reply,
                } => {
                    let _ = reply.send(LogRing::snapshot_of(
                        &state,
                        &self.instance_id,
                        after,
                        limit,
                        instance.as_deref(),
                    ));
                }
            }
        }
    }
}

/// The instance id of a fresh ring: 32 hex characters, unpredictable
/// between processes - the two std `RandomState`s hash with OS-random
/// `SipHash` keys, the only randomness std exposes. The id detects a restart
/// (logbuf.py 53), it is not a secret.
fn random_hex() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX));
    let tick = COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut out = String::with_capacity(32);
    for seed in [nanos, tick] {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u64(seed);
        let _ = write!(out, "{:016x}", hasher.finish());
    }
    out
}

/// The `ANSI` of logbuf.py 15, applied as `ANSI.sub("", text)` does, by hand
/// as a state machine with the regex's exact alternatives and order:
///
/// * `\x1b[` + parameter bytes `0x30..=0x3F` + intermediate bytes
///   `0x20..=0x2F` + ONE final byte `0x40..=0x7E` (the classes are disjoint,
///   so Python's backtracking cannot re-split them: the scan is
///   deterministic);
/// * `\x1b]` + anything but BEL/ESC + a BEL or ST (`ESC \`) terminator -
///   unterminated OSC text SURVIVES (no alternative matches a bare `\x1b]`);
/// * a Fe escape `\x1b` + one byte of `[@-Z\_-]` - the class ranges `@-Z`
///   and `\\-_`, so 0x40-0x5A and 0x5C-0x5F: `]` (0x5D) is IN it, and a
///   failed OSC alternative falls back to this one (Python's regex tries
///   the alternatives in order at the same position).
///
/// A `\x1b` that starts none of these is literal text.
#[must_use]
pub fn strip_ansi(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] != '\u{1b}' {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        let next = chars.get(i + 1).copied();
        let consumed = match next {
            Some('[') => csi_end(&chars, i),
            Some(']') => osc_end(&chars, i).or(Some(i + 2)),
            Some(c) if is_fe_escape(c) => Some(i + 2),
            Some(_) | None => None,
        };
        if let Some(end) = consumed {
            i = end;
        } else {
            out.push('\u{1b}');
            i += 1;
        }
    }
    out
}

/// A Fe escape final byte: `[@-Z\_-]` - 0x40-0x5A and 0x5C-0x5F.
fn is_fe_escape(c: char) -> bool {
    matches!(c, '\u{40}'..='\u{5a}' | '\u{5c}'..='\u{5f}')
}

/// The end of a CSI sequence started at `i`, or `None` when incomplete.
fn csi_end(chars: &[char], i: usize) -> Option<usize> {
    let mut j = i + 2;
    while chars.get(j).is_some_and(|c| matches!(c, '\u{30}'..='\u{3f}')) {
        j += 1;
    }
    while chars.get(j).is_some_and(|c| matches!(c, '\u{20}'..='\u{2f}')) {
        j += 1;
    }
    if chars.get(j).is_some_and(|c| matches!(c, '\u{40}'..='\u{7e}')) {
        Some(j + 1)
    } else {
        None
    }
}

/// The end of an OSC string started at `i`, or `None` when unterminated.
fn osc_end(chars: &[char], i: usize) -> Option<usize> {
    let mut j = i + 2;
    while chars.get(j).is_some_and(|c| *c != '\u{7}' && *c != '\u{1b}') {
        j += 1;
    }
    match chars.get(j) {
        Some('\u{7}') => Some(j + 1),
        Some('\u{1b}') if chars.get(j + 1) == Some(&'\\') => Some(j + 2),
        Some(_) | None => None,
    }
}

/// Python's `str.strip` whitespace (the `Py_UNICODE_ISSPACE` set).
#[must_use]
pub fn py_isspace(c: char) -> bool {
    matches!(c,
        ' ' | '\t' | '\n' | '\u{b}' | '\u{c}' | '\r'
        | '\u{1c}'..='\u{1f}' | '\u{85}' | '\u{a0}' | '\u{1680}'
        | '\u{2000}'..='\u{200a}' | '\u{2028}' | '\u{2029}'
        | '\u{202f}' | '\u{205f}' | '\u{3000}')
}

/// Python's `str.splitlines` (logbuf.py 36): the breaks are LF, CR, CRLF
/// (as ONE break), VT (0x0B), FF (0x0C), the FS/GS/RS separators
/// (0x1C..=0x1E), NEL (U+0085), LS (U+2028) and PS (U+2029); no trailing
/// empty field.
fn splitlines(text: &str) -> Vec<&str> {
    fn is_break(c: char) -> bool {
        matches!(
            c,
            '\n' | '\r' | '\u{b}' | '\u{c}' | '\u{1c}' | '\u{1d}' | '\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    }
    let mut lines = Vec::new();
    let mut start = 0;
    let mut it = text.char_indices();
    while let Some((idx, c)) = it.next() {
        if !is_break(c) {
            continue;
        }
        lines.push(&text[start..idx]);
        let mut end = idx + c.len_utf8();
        if c == '\r' && text[end..].starts_with('\n') {
            end += 1;
            it.next(); // the LF of the CRLF is part of THIS break
        }
        start = end;
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// The stamp the server puts before each engine line it writes to
/// engine.log: `%m-%d %H:%M:%S ` of 15 characters (`serve/util/loglevel.py`
/// 17-18).
const STAMP_LEN: usize = 15;

/// `unstamp` (basalt @ 0db0a4faa `serve/util/loglevel.py` 33-36): the line
/// without the leading `\d\d-\d\d \d\d:\d\d:\d\d ` stamp.
///
/// `rust_differs`: Python's `\d` matches any Unicode decimal digit, so a stamp
/// written with, say, fullwidth digits is stripped there. This check is
/// byte-wise and ASCII-only (`is_ascii_digit`), so it leaves such a line
/// untouched. Engine stamps are always ASCII and a correct Unicode
/// decimal-digit table is out of scope here, so the ASCII behaviour is kept
/// deliberately.
#[must_use]
pub fn unstamp(line: &str) -> &str {
    if is_stamp_prefix(line) {
        &line[STAMP_LEN..]
    } else {
        line
    }
}

/// `\d\d-\d\d \d\d:\d\d:\d\d `: a separator at 2, 5, 8, 11 and 14, digits
/// everywhere else.
const SEPARATORS: [(usize, u8); 5] = [(2, b'-'), (5, b' '), (8, b':'), (11, b':'), (14, b' ')];

fn is_stamp_prefix(line: &str) -> bool {
    let b = line.as_bytes();
    if b.len() < STAMP_LEN {
        return false;
    }
    b[..STAMP_LEN]
        .iter()
        .enumerate()
        .all(|(i, &c)| match SEPARATORS.iter().find(|(p, _)| *p == i) {
            Some((_, s)) => c == *s,
            None => c.is_ascii_digit(),
        })
}

/// The parts of an engine log line (`serve/util/loglevel.py` 38-55).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EngineLine {
    /// `"basalt generate"`; `"basalt"` for a line of no area.
    pub tag: String,
    /// INFO, WARN or ERR.
    pub level: Level,
    /// The message, without the tag and the marker.
    pub text: String,
}

/// `engine_line` (basalt @ 0db0a4faa `serve/util/loglevel.py` 46-55): the
/// LEGACY `basalt warning: `/`basalt error: ` lines first, then the ENGINE
/// tag `(?: [\w-]+)*` and the optional ` warning:`/` error:` marker with the
/// Python's one backtrack: a level whose following single space is missing
/// falls back to the marker-less reading.
#[must_use]
pub fn engine_line(line: &str) -> Option<EngineLine> {
    let line = unstamp(line);
    for (marker, level) in [("basalt warning: ", Level::Warn), ("basalt error: ", Level::Err)] {
        if let Some(text) = line.strip_prefix(marker) {
            return Some(EngineLine {
                tag: "basalt".to_string(),
                level,
                text: text.to_string(),
            });
        }
    }
    let rest = line.strip_prefix("basalt")?;
    let mut pos = 0;
    if rest[pos..].starts_with('-') {
        let mut j = pos + 1;
        while rest[j..].starts_with(|c: char| c.is_ascii_lowercase()) {
            j += 1;
        }
        if j > pos + 1 {
            pos = j;
        }
    }
    while let Some(after_space) = rest[pos..].strip_prefix(' ') {
        let mut j = 0;
        while after_space[j..].starts_with(|c: char| c == '-' || c == '_' || c.is_alphanumeric()) {
            j += 1;
        }
        if j == 0 {
            break;
        }
        pos += 1 + j;
    }
    let rest_at = &rest[pos..];
    let after_colon = rest_at.strip_prefix(':')?;
    let tag = &line[..pos + "basalt".len()];
    for (marker, level) in [(" warning:", Level::Warn), (" error:", Level::Err)] {
        if let Some(after_level) = after_colon.strip_prefix(marker) {
            if let Some(text) = after_level.strip_prefix(' ') {
                return Some(EngineLine {
                    tag: tag.to_string(),
                    level,
                    text: text.to_string(),
                });
            }
        }
    }
    let text = after_colon.strip_prefix(' ')?;
    Some(EngineLine {
        tag: tag.to_string(),
        level: Level::Info,
        text: text.to_string(),
    })
}

/// `server_level` (basalt @ 0db0a4faa `serve/util/loglevel.py` 58-61): a
/// `[server] ` line states its level with `warning`/`error` followed by
/// `": "` or two-or-more spaces (`serve/handler.py` startup block); anything
/// else after the prefix reads `info`, and a line without the prefix is
/// `None`.
#[must_use]
pub fn server_level(line: &str) -> Option<Level> {
    let rest = line.strip_prefix("[server] ")?;
    if let Some(after) = rest.strip_prefix("warning") {
        if after.starts_with(": ") || after.starts_with("  ") {
            return Some(Level::Warn);
        }
    } else if let Some(after) = rest.strip_prefix("error") {
        if after.starts_with(": ") || after.starts_with("  ") {
            return Some(Level::Err);
        }
    }
    Some(Level::Info)
}

const TRACEBACK: &str = "Traceback (most recent call last):";
const CHAINED: [&str; 2] = [
    "During handling of the above exception",
    "The above exception was the direct cause",
];

/// `LevelReader` (basalt @ 0db0a4faa `serve/util/loglevel.py` 64-81): the
/// level of the lines of one stream, read in order - a traceback spans
/// lines.
#[derive(Clone, Debug, Default)]
pub struct LevelReader {
    in_traceback: bool,
}

impl LevelReader {
    /// A reader at the start of a stream.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The level of the next line of the stream.
    pub fn read(&mut self, line: &str) -> Level {
        let line = unstamp(line);
        if line.starts_with(TRACEBACK) {
            self.in_traceback = true;
            return Level::Err;
        }
        if CHAINED.iter().any(|p| line.starts_with(p)) {
            self.in_traceback = false;
            return Level::Err;
        }
        if self.in_traceback {
            let indented = matches!(line.chars().next(), Some(' ' | '\t'));
            if !indented && !line.chars().all(py_isspace) {
                self.in_traceback = false; // the exception line ends the block
            }
            return Level::Err;
        }
        if let Some(e) = engine_line(line) {
            return e.level;
        }
        server_level(line).unwrap_or(Level::Info)
    }
}

/// One line the tracing layer sends to its sink: the source and the text,
/// with the `[server] ` prefix and the level marker the ring's reader will
/// find.
#[derive(Clone, Debug)]
pub struct LogLine {
    /// The source: the server's own lines are `"srv"`.
    pub src: &'static str,
    /// The line, already prefixed and marked.
    pub text: String,
}

/// The sink of the tracing layer: it MUST NOT block (a logging layer must
/// not hold up the caller that logs); a bounded sink drops what does not
/// fit.
pub type LineSink = Arc<dyn Fn(LogLine) + Send + Sync>;

/// The "srv" tee's OWN filter: ONE directive - `INFO` for the target
/// `flowtilla`, `OFF` for everything else (`Targets`' default). `Targets`
/// matches a target by PREFIX (`meta.target().starts_with(target)`,
/// tracing-subscriber 0.3.23 `src/filter/directive.rs`), so this one directive
/// covers `"flowtilla"` and every `"flowtilla_*"` crate, including crates added
/// later; the known edge is any target that merely starts with `flowtilla`
/// (say `flowtillaish`), harmless since no dependency is named so. Python's
/// tee copies only the process's OWN prints into the ring - `serve/server.py`
/// 609-611 wraps `sys.stdout`/`sys.stderr` in `TeeStream`, and `TeeStream`
/// (basalt @ 0db0a4faa `serve/util/logbuf.py` 66-81) adds each complete line
/// the process prints to the buffer as `"srv"` - so a dependency's warning (a
/// failing OTLP export, a hyper error) is not flowtilla's own print and must
/// not reach `/api/logs`. Filtering the tee also keeps the registry's max
/// level at the console's `info` instead of raising it to `TRACE`, so hyper's,
/// h2's, tokio's and reqwest's `trace!`/`debug!` never become live.
#[must_use]
pub fn srv_targets() -> tracing_subscriber::filter::Targets {
    use tracing_subscriber::filter::{LevelFilter, Targets};
    Targets::new().with_target("flowtilla", LevelFilter::INFO)
}

/// A `tracing` layer that only SENDS: each event's `message` text becomes
/// one [`LogLine`] for the sink, which the wiring turns into
/// `ring.add("srv", ...)`. WARN and ERROR events carry the marker Python's
/// server lines use (`[server] warning: `/`[server] error: `,
/// `serve/util/loglevel.py` 9-10) so the ring's `server_level` reads them;
/// other levels go out as plain `[server] ` lines. The layer formats nothing
/// beyond the prefix, locks nothing and never blocks.
///
/// Installation (the hub's wiring, outside this file):
/// `Registry::default().with(fmt layer).with(LogLineLayer::new(sink))` in
/// the subscriber the start-up assembles, the sink feeding the shared
/// `LogRing`.
#[derive(Clone)]
pub struct TracingLogLayer {
    sink: LineSink,
}

impl TracingLogLayer {
    /// The layer that hands every event's line to `sink`.
    #[must_use]
    pub fn new(sink: LineSink) -> Self {
        Self { sink }
    }
}

impl<S: Subscriber> Layer<S> for TracingLogLayer {
    fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
        // Read the level FIRST and drop DEBUG/TRACE before `event.record`
        // formats the fields: the layer's hot path runs on every request and
        // every SSE chunk, and must not pay to `format!("{value:?}")` lines it
        // is about to drop. Python's ring holds stream output - `TeeStream`,
        // `tail_file`, `stderr_sink` (logbuf.py 69-81, 141-172; server.py 488)
        // - and the server writes no DEBUG/TRACE lines to it, so the layer
        // drops those events rather than invent lines Python never had.
        let level = *event.metadata().level();
        if matches!(level, tracing::Level::DEBUG | tracing::Level::TRACE) {
            return;
        }
        // The server's own events only: Python's ring receives `[server] `
        // lines through the server's stdout/stderr tee alone
        // (`basalt @ 0db0a4faa serve/server.py 610-611`), never a
        // dependency's log, so a hyper/tower/... event must not enter it.
        if !event.metadata().target().starts_with("flowtilla") {
            return;
        }
        let mut visitor = MessageVisitor::default();
        event.record(&mut visitor);
        let Some(message) = visitor.message else {
            return;
        };
        // The DEBUG/TRACE early return above already dropped the two levels that
        // carry no line, so only INFO/WARN/ERROR reach here: resolve the prefix
        // (`_` is INFO) and there is no unreachable arm to carry.
        let prefix = match level {
            tracing::Level::WARN => "[server] warning: ",
            tracing::Level::ERROR => "[server] error: ",
            _ => "[server] ",
        };
        let text = format!("{prefix}{message}");
        (self.sink)(LogLine { src: "srv", text });
    }
}

/// The `message` field of an event: `record_str` takes a literal or
/// `format_args`-free text, `record_debug` takes the Display/Debug-wrapped
/// values the macros record for the implicit message.
#[derive(Default)]
struct MessageVisitor {
    message: Option<String>,
}

impl tracing::field::Visit for MessageVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "message" {
            self.message = Some(value.to_string());
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" {
            self.message = Some(format!("{value:?}"));
        }
    }
}

/// The seconds stamp the tail gives its lines (the Python's `add` reads
/// `time.time` itself, logbuf.py 35).
fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64())
}

/// Python's `round(t, 3)` of logbuf.py 32: an entry's `t` to three decimals.
/// [`LogRing::add`] runs every `now` through it, so a tail line and a tracing
/// line carry the same rounded stamp the Python's `add` gives its lines.
///
/// Python's `round(x, 3)` rounds the EXACT decimal value of `x` half-even.
/// Rust's fixed-precision formatting does the same (it rounds the value's
/// exact decimal expansion), so formatting `t` to three places and parsing
/// the result back is `CPython`'s rounding, ties included:
/// `round(0.0625, 3)` is `0.062` and so is this. `parse` of Rust's own
/// formatted float cannot fail; `unwrap_or(t)` only keeps the function
/// total. Pinned by `logs_tm6_the_stamp_rounding_matches_python_round`.
fn py_round3(t: f64) -> f64 {
    format!("{t:.3}").parse::<f64>().unwrap_or(t)
}

/// The two targets of an engine load bar
/// (`LoadBars.WEIGHTS` and `LoadBars.TABLE`, basalt @ 0db0a4faa
/// `serve/engine/progress.py` 74-75): `weights` is every model byte placed -
/// the one bar - and `ngram` the n-gram table locked into RAM, which has its
/// own row outside the total.
const LOAD_TARGETS: [&str; 2] = ["weights", "ngram"];

/// `load_progress` (basalt @ 0db0a4faa `serve/engine/progress.py` 427-435):
/// `(target, done, total)` from an engine `basalt load: <target> <done>
/// <total>` line whose target is one of [`LOAD_TARGETS`], `None` for anything
/// else. The Python's `line.split()` with no argument splits on any run of
/// whitespace and keeps no empty field ([`py_split`]), and its `int()` of the
/// two figures takes a sign and underscores between digits ([`py_int_word`]).
///
/// The server's engine tail drops exactly the lines this answers `Some` for
/// (`serve/server.py` 484: `skip=lambda line: load_progress(line) is not
/// None`), so a load bar never reaches the ring while the engine's other lines
/// do - including a bar whose figures are not integers, which the Python's
/// `int()` raises on and this answers `None` for.
#[must_use]
pub fn load_progress(line: &str) -> Option<(String, i64, i64)> {
    let parts = py_split(line);
    if parts.len() != 5 || parts[0] != "basalt" || parts[1] != "load:" || !LOAD_TARGETS.contains(&parts[2]) {
        return None;
    }
    let done = py_int_word(parts[3])?;
    let total = py_int_word(parts[4])?;
    Some((parts[2].to_owned(), done, total))
}

/// `str.split()` with no argument: the fields between runs of Python's
/// whitespace - [`py_isspace`]'s set, which is wider than
/// [`str::split_whitespace`]'s, holding U+001C-U+001F, the file, group, record
/// and unit separators - with no empty field.
fn py_split(line: &str) -> Vec<&str> {
    let mut fields = Vec::new();
    let mut rest = line;
    while let Some(at) = rest.find(|c: char| !py_isspace(c)) {
        let tail = &rest[at..];
        let end = tail.find(|c: char| py_isspace(c)).unwrap_or(tail.len());
        fields.push(&tail[..end]);
        rest = &tail[end..];
    }
    fields
}

/// Python's `int(word)` as [`load_progress`] meets it: the word came out of a
/// `str.split`, so it carries no surrounding whitespace, and what is left is
/// an optional sign and decimal digits a single `_` may separate
/// (`int("1_0")` is 10; `int("_1")`, `int("1_")` and `int("1__0")` are all
/// `ValueError`, as is a bare sign or no digit at all).
///
/// `rust_differs`: Python's `int` is unbounded, so a figure past `i64` still
/// parses there; here it is `None`, and [`load_progress`] then answers `None`
/// for the whole line. A load bar of that size is not a figure an engine log
/// carries.
fn py_int_word(word: &str) -> Option<i64> {
    let body = word.trim_matches(py_isspace);
    let (negative, digits) = match body.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, body.strip_prefix('+').unwrap_or(body)),
    };
    let mut plain = String::with_capacity(digits.len());
    let mut last_digit = false;
    for c in digits.chars() {
        if c == '_' {
            if !last_digit {
                return None;
            }
            last_digit = false;
            continue;
        }
        plain.push(char::from_digit(c.to_digit(10)?, 10)?);
        last_digit = true;
    }
    if !last_digit {
        return None;
    }
    let value: i64 = plain.parse().ok()?;
    Some(if negative { -value } else { value })
}

/// `tail_file` (basalt @ 0db0a4faa `serve/util/logbuf.py` 141-172) as a
/// task: follow `path` from its END, adding complete lines to the ring from
/// `src`; a missing file is waited for, a shrunk one (a rotation) is reread
/// from 0, a partial line waits for its newline, a trailing `\r` is off and
/// undecodable bytes come through as U+FFFD; `skip` drops lines the caller
/// names. `poll` is the wait between looks at the file (Python: `poll_s`).
/// A tail caller's line filter: a line the predicate names is dropped
/// (Python's `skip`, logbuf.py 141).
pub type Skip = Arc<dyn Fn(&str) -> bool + Send + Sync>;

pub async fn tail_file(ring: Arc<LogRing>, path: PathBuf, src: String, poll: Duration, skip: Option<Skip>) {
    // The start probe is ONE synchronous stat, as Python's is
    // (`basalt @ 0db0a4faa serve/util/logbuf.py 145-147`), and it runs in
    // the future's first poll, so a caller may rely on the start position
    // being taken by then - `logs_tm6_tail_waits_for_a_missing_file` polls
    // the future once by hand and needs the probe to have seen no file.
    // Only the later READ passes are the ones that run on the blocking pool.
    let mut pos = std::fs::metadata(&path).map_or(0, |m| m.len());
    let mut partial: Vec<u8> = Vec::new();
    loop {
        // One read pass does blocking `std::fs` I/O of up to 1 MiB, so it runs
        // on the blocking pool. `pos`/`partial` move into the pass and come
        // back out (the workspace bans locks, so there is no shared state to
        // guard); the handle, path, source and filter are cloned in because
        // they outlive the pass.
        let pass_path = path.clone();
        let pass_src = src.clone();
        let pass_skip = skip.clone();
        let pass_ring = ring.clone();
        let mut cur_pos = std::mem::take(&mut pos);
        let mut cur_partial = std::mem::take(&mut partial);
        let Ok((read, next_pos, next_partial)) = tokio::task::spawn_blocking(move || {
            let read = tail_step(
                &pass_path,
                &mut cur_pos,
                &mut cur_partial,
                &pass_ring,
                &pass_src,
                pass_skip.as_ref(),
            );
            (read, cur_pos, cur_partial)
        })
        .await
        else {
            // The pass panicked and took `pos`/`partial` down with it; the
            // tail cannot continue faithfully, so it ends.
            break;
        };
        pos = next_pos;
        partial = next_partial;
        if read {
            // A big append is many passes back to back: yield so other tasks on
            // this runtime tick between them. The reads ran on the blocking
            // pool, not here, so the runtime is free to run them.
            tokio::task::yield_now().await;
        } else {
            tokio::time::sleep(poll).await;
        }
    }
}

/// One pass of the tail: `true` when the file had bytes to read (the loop
/// runs straight on, as Python's `continue` at logbuf.py 168), `false` on
/// "nothing new" or any error (the Python's `except OSError: pass`).
fn tail_step(
    path: &Path,
    pos: &mut u64,
    partial: &mut Vec<u8>,
    ring: &LogRing,
    src: &str,
    skip: Option<&Skip>,
) -> bool {
    let Ok(size) = std::fs::metadata(path) else {
        return false;
    };
    let size = size.len();
    if size < *pos {
        *pos = 0;
        partial.clear();
    }
    if size <= *pos {
        return false;
    }
    let want = usize::try_from(size - *pos).unwrap_or(1 << 20).min(1 << 20);
    let Ok(mut file) = std::fs::File::open(path) else {
        return false;
    };
    if file.seek(SeekFrom::Start(*pos)).is_err() {
        return false;
    }
    let mut buf = vec![0_u8; want];
    let Ok(read) = file.read(&mut buf) else {
        return false;
    };
    *pos += read as u64;
    let mut data = std::mem::take(partial);
    data.extend_from_slice(&buf[..read]);
    let mut pieces = data.split(|b| *b == b'\n');
    let rest = pieces.next_back().unwrap_or_default().to_vec();
    partial.extend_from_slice(&rest);
    for line in pieces {
        let trimmed = trim_cr_suffix(line);
        let text = String::from_utf8_lossy(trimmed).into_owned();
        if skip.is_some_and(|f| f(&text)) {
            continue;
        }
        // This pass runs on the blocking pool, so a full command channel
        // WAITS instead of dropping: a >2048-line append in one 1 MiB read
        // must land whole, as Python's lock-held `add` keeps it.
        ring.add_blocking(src, &text, unix_now());
    }
    true
}

/// `line.rstrip(b"\r")` of logbuf.py 163: off with every trailing CR.
fn trim_cr_suffix(line: &[u8]) -> &[u8] {
    let mut end = line.len();
    while end > 0 && line[end - 1] == b'\r' {
        end -= 1;
    }
    &line[..end]
}
