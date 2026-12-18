//! Flowtilla's in-server HTTP recorder (RC1b): the same v1 record, the same
//! privacy and retention rules as the `RC1a` proxy (`tools/recorder/recorder.py`),
//! written from inside the server instead of in front of it.
//!
//! # What it is
//!
//! A capture middleware ([`capture`]) wired into the real router fronts every
//! request the server answers - generation, control, status, the web UI, the
//! 404/405/5xx answers included - and writes one v1 record per completed answer
//! to a per-day JSONL store. It observes the request body and the response body
//! stream as they pass through and never changes a response, a status, a header,
//! a stream's chunking or its timing: forwarding stays unbuffered, the record is
//! written from the bytes already on their way. Recording is **opt-in**; with
//! the store variable unset the middleware is not even mounted, so the default
//! server pays nothing.
//!
//! # Switching it on (environment)
//!
//! The recorder is configured by four environment variables, read once at
//! start-up in the `FLOWTILLA_TELEMETRY` style (`main.rs`):
//!
//! | variable | meaning | default |
//! | --- | --- | --- |
//! | `FLOWTILLA_RECORD_STORE` | the store directory. **Unset or empty is OFF** - the default, zero recording overhead. There is no default path; a store is always named. | (off) |
//! | `FLOWTILLA_RECORD_RETAIN_DAYS` | delete day files older than this many days | `14` |
//! | `FLOWTILLA_RECORD_MAX_BYTES` | delete the oldest day files until the store is under this many bytes | `10 GiB` (10737418240) |
//! | `FLOWTILLA_RECORD_CAP` | the most one request or answer records; past it the record says `"truncated": true` and forwarding goes on whole | `64 MiB` (67108864) |
//!
//! An invalid value - a non-integer, or a number below 1 for the three bounds -
//! refuses the start (the normal start-up error path, exit 2), and so does a
//! store the recorder refuses (below). The recorder never panics on a bad
//! setting.
//!
//! # Privacy and retention (the `RC1a` rules, [`store`])
//!
//! * The store must be outside every git checkout and worktree: a store whose
//!   real path, or any parent of it, holds a `.git` entry is refused, and a
//!   symlink at the store path is refused rather than followed. A refusal at
//!   start-up is a clear error and a non-zero exit (`RC1a` exits 2).
//! * The store directory is mode 0700 (an existing one too), every day file
//!   0600, opened without following symlinks (`O_NOFOLLOW`), and never written
//!   outside the store.
//! * Files are per UTC day (`YYYY-MM-DD.jsonl`, the date of the request's
//!   start). Retention deletes old day files at start and hourly; today's file
//!   is never deleted, and if today's file alone passes the byte cap the day
//!   stops recording while forwarding goes on.
//! * The values of `authorization`, `proxy-authorization`, `x-api-key`,
//!   `api-key`, `cookie` and `set-cookie` are recorded as `<redacted>`
//!   ([`record::REDACTED_HEADERS`]); the real values are never written and never
//!   logged. A record's body may hold prompts, so the store stays outside git
//!   and mode 0600.
//!
//! # The record (v1)
//!
//! One JSON object per line, written when the answer ends (so a file is in end
//! order), with the keys [`record::Record`] documents. `tools/recorder/replay.py`
//! reads a store written here exactly as it reads the proxy's.
//!
//! # Rust differences from the Python proxy
//!
//! The proxy is a separate process in front of the serving port; this recorder
//! is a layer inside it. The unavoidable differences, each pinned in
//! [`record`]/[`capture`]:
//!
//! * **Request body of a request the server never reads.** The proxy reads a
//!   request whole before forwarding it. This recorder tees the body as the
//!   handler reads it, so a request a gate refuses before reading its body (a
//!   401 with no key, say) records the body the server actually saw - possibly
//!   none. The answer, status and headers are always recorded.
//! * **Header-name case and order.** hyper normalises header names to lower
//!   case and stores them in a `HeaderMap` whose iteration follows the map's
//!   internal hash-table order, not the client's order; the proxy keeps the case
//!   and order the client sent. HTTP names are case-insensitive and `replay.py`
//!   matches them lower-cased, so a replay is unaffected. Repeated headers stay
//!   separate pairs in both.
//! * **`error` values.** `null` for a completed answer, `"client disconnected"`
//!   when the client cancels or leaves before the answer ends, and
//!   `"upstream: ..."` when a response body's own stream errors after headers
//!   were sent (the engine's answer failing). The proxy writes the same three
//!   kinds; its `"upstream"` failures come from the upstream connection, this
//!   recorder's from the body stream's error.
//! * **Chunk boundaries.** A `chunks` piece is one stream chunk as the route
//!   produced it; the proxy's pieces are its `read1` sizes. The concatenation is
//!   the same bytes, and `replay.py` re-sends the body whole.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, Sender, SyncSender, TrySendError};
use std::sync::Arc;
use std::time::Duration;

pub(crate) mod capture;
pub mod clock;
pub mod record;
pub mod store;

pub use record::Record;

/// The default retention age, in days (`recorder.py`'s `--retain-days` default).
pub const DEFAULT_RETAIN_DAYS: u64 = 14;
/// The default store byte cap, 10 GiB (`recorder.py`'s `--max-bytes` default).
pub const DEFAULT_MAX_BYTES: u64 = 10 * 1024 * 1024 * 1024;
/// The default per-request/answer recording cap, 64 MiB (`recorder.py`'s
/// `--record-cap` default).
pub const DEFAULT_RECORD_CAP: u64 = 64 * 1024 * 1024;
/// The hourly retention beat (`recorder.py`'s `hourly_expire` sleeps 3600 s).
const EXPIRY_PERIOD: Duration = Duration::from_secs(3600);
/// The most complete records waiting for the writer thread at once (a queue
/// full drops records with a warning rather than holding an answer).
const MAX_QUEUED_RECORDS: usize = 256;
/// The most bytes of queued records before new ones are dropped: a single
/// record may be larger than this and is still queued when the queue is empty,
/// so a burst can hold at most this budget plus one oversized line.
const MAX_QUEUED_BYTES: usize = 64 * 1024 * 1024;

/// The recorder's settings, read from the environment once at start-up
/// ([`RecorderConfig::from_env`]).
#[derive(Debug, Clone)]
pub struct RecorderConfig {
    /// The store directory (the path as given; [`Recorder`] resolves it).
    pub store: PathBuf,
    /// How many days a day file is kept.
    pub retain_days: u64,
    /// The store byte cap retention deletes the oldest day files down to.
    pub max_bytes: u64,
    /// The most one request or answer records.
    pub record_cap: usize,
}

impl RecorderConfig {
    /// Read the four `FLOWTILLA_RECORD_*` variables through `get` (the
    /// `FLOWTILLA_TELEMETRY` style: `main.rs` passes
    /// `|key| std::env::var(key).ok()`, a test passes a map's lookup).
    ///
    /// `Ok(None)` is the recorder OFF - `FLOWTILLA_RECORD_STORE` unset, empty or
    /// whitespace-only, the default. `Ok(Some(config))` is a configured
    /// recorder. `Err` is a refused setting: a bound that is not a whole number
    /// or is below 1. The store itself is checked and prepared by
    /// [`Recorder::new`], not here.
    ///
    /// # Errors
    ///
    /// A clear sentence naming the variable when one of the three bounds is set
    /// to something other than a whole number >= 1, or to a number too large for
    /// this platform's `usize`.
    pub fn from_env(get: impl Fn(&str) -> Option<String>) -> Result<Option<Self>, String> {
        let store = get("FLOWTILLA_RECORD_STORE")
            .map(|store| store.trim().to_owned())
            .filter(|store| !store.is_empty());
        let Some(store) = store else {
            return Ok(None);
        };
        let retain_days = bounded(&get, "FLOWTILLA_RECORD_RETAIN_DAYS", DEFAULT_RETAIN_DAYS)?;
        let max_bytes = bounded(&get, "FLOWTILLA_RECORD_MAX_BYTES", DEFAULT_MAX_BYTES)?;
        let record_cap = bounded(&get, "FLOWTILLA_RECORD_CAP", DEFAULT_RECORD_CAP)?;
        let record_cap = usize::try_from(record_cap)
            .map_err(|_| "recorder: FLOWTILLA_RECORD_CAP is too large for this platform".to_owned())?;
        Ok(Some(Self {
            store: PathBuf::from(store),
            retain_days,
            max_bytes,
            record_cap,
        }))
    }
}

/// One of the three bounds: its variable read through `get`, the default when
/// unset or empty, and an error when it is set to something other than a whole
/// number >= 1 (the Python's `--retain-days`/`--max-bytes` `>= 1` rule, applied
/// to all three so a degenerate cap is a refusal, never a silent no-op).
fn bounded(get: &impl Fn(&str) -> Option<String>, key: &str, default: u64) -> Result<u64, String> {
    let Some(raw) = get(key) else { return Ok(default) };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(default);
    }
    let value: u64 = trimmed
        .parse()
        .map_err(|_| format!("recorder: {key} must be a whole number, got {raw:?}"))?;
    if value < 1 {
        return Err(format!("recorder: {key} must be >= 1, got {value}"));
    }
    Ok(value)
}

/// One job for the writer thread: a whole record line for a day, a flush
/// request whose acknowledgment says every job filed before it is on disk, or
/// the graceful-stop marker.
enum WriteJob {
    /// A whole JSONL line for the day (`YYYY-MM-DD`) of the request's start.
    Record { day: String, line: Vec<u8> },
    /// Acknowledge once every job filed before this one has been written.
    Flush(Sender<bool>),
    /// Acknowledge once every job filed before this one has been written, then
    /// end the writer thread.
    Shutdown(Sender<()>),
}

impl WriteJob {
    fn bytes(&self) -> usize {
        match self {
            Self::Record { line, .. } => line.len(),
            Self::Flush(_) | Self::Shutdown(_) => 0,
        }
    }
}

/// The byte budget of the writer queue, bounded so a burst of large answers
/// cannot grow memory without limit; the writer releases a job's bytes after
/// writing it.
struct QueueBudget {
    queued: AtomicUsize,
    max: usize,
}

impl QueueBudget {
    fn try_reserve(&self, bytes: usize) -> bool {
        if bytes == 0 {
            return true;
        }
        let mut current = self.queued.load(Ordering::Acquire);
        loop {
            // An oversized single record is allowed when the queue is empty;
            // while it waits, everything else sees the budget exceeded.
            if current > 0 && current.saturating_add(bytes) > self.max {
                return false;
            }
            match self.queued.compare_exchange_weak(
                current,
                current.saturating_add(bytes),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return true,
                Err(actual) => current = actual,
            }
        }
    }

    fn release(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let _ = self.queued.try_update(Ordering::AcqRel, Ordering::Acquire, |current| {
            Some(current.saturating_sub(bytes))
        });
    }
}

/// The recorder: a configured store, a writer thread that appends records to it
/// one line at a time, and the retention rules. Cloned into an `Arc` and handed
/// to the capture middleware as route state; the middleware calls [`Recorder::record`]
/// when an answer ends.
pub struct Recorder {
    config: RecorderConfig,
    /// The store's real path (symlinks resolved, [`store::prepare_store`]).
    store: PathBuf,
    /// The bounded writer queue; a record is dropped with a warning when it is
    /// full so an answer is never held for recording.
    tx: SyncSender<WriteJob>,
    /// The queue's byte budget, released by the writer as jobs are written.
    budget: Arc<QueueBudget>,
    /// Set by [`Recorder::shutdown`]: after it, no new record is queued.
    closed: AtomicBool,
}

impl Recorder {
    /// Validate and prepare the store, then start the writer thread.
    ///
    /// # Errors
    ///
    /// [`store::prepare_store`]'s refusal - a store inside a git checkout, a
    /// symlink at the store path, a store that is not a directory - or a writer
    /// thread that cannot start.
    pub fn new(config: RecorderConfig) -> Result<Self, String> {
        let store = store::prepare_store(&config.store)?;
        let (tx, rx) = sync_channel::<WriteJob>(MAX_QUEUED_RECORDS);
        let budget = Arc::new(QueueBudget {
            queued: AtomicUsize::new(0),
            max: MAX_QUEUED_BYTES,
        });
        let writer_budget = Arc::clone(&budget);
        let writer_store = store.clone();
        let max_bytes = config.max_bytes;
        // The writer thread's loop: one thread owns the store's append path, so
        // concurrent answers never interleave partial lines. Each record is a
        // whole line appended in one write ([`store::append_record`]); a day whose
        // file is already over the byte cap stops recording (warned once) while
        // forwarding goes on, exactly as `Recorder.write`'s `stopped_dates` does.
        std::thread::Builder::new()
            .name("flowtilla-recorder".to_owned())
            .spawn(move || {
                let mut stopped: std::collections::HashSet<String> = std::collections::HashSet::new();
                while let Ok(job) = rx.recv() {
                    let bytes = job.bytes();
                    match job {
                        WriteJob::Flush(ack) => {
                            // Every job filed before this flush is on disk (this
                            // thread processes the channel in order).
                            let _ = ack.send(true);
                        }
                        WriteJob::Shutdown(ack) => {
                            let _ = ack.send(());
                            break;
                        }
                        WriteJob::Record { day, line } => {
                            // A day that is not date-shaped is never joined onto
                            // the store path: the record is dropped rather than
                            // risk a write outside the store.
                            if clock::parse_day_file(&format!("{day}.jsonl")).is_none() {
                                tracing::warn!("recorder: refusing a record for the non-date day {day:?}");
                            } else if stopped.contains(&day) {
                                // The day already crossed the byte cap.
                            } else {
                                let path = writer_store.join(format!("{day}.jsonl"));
                                if std::fs::metadata(&path).is_ok_and(|metadata| metadata.len() > max_bytes) {
                                    stopped.insert(day.clone());
                                    tracing::warn!(
                                        "recorder: {} is over the byte cap; stopping records for this day, still forwarding",
                                        path.display()
                                    );
                                } else if let Err(err) = store::append_record(&path, &line) {
                                    tracing::warn!("recorder: could not write record: {err}");
                                }
                            }
                            writer_budget.release(bytes);
                        }
                    }
                }
            })
            .map_err(|err| format!("recorder: cannot start the writer thread: {err}"))?;
        Ok(Self {
            config,
            store,
            tx,
            budget,
            closed: AtomicBool::new(false),
        })
    }

    /// The store's real path.
    #[must_use]
    pub fn store_path(&self) -> &Path {
        &self.store
    }

    /// The most one request or answer records.
    #[must_use]
    pub fn record_cap(&self) -> usize {
        self.config.record_cap
    }

    /// File one completed record: the day (`YYYY-MM-DD`, the request's start)
    /// and the whole JSONL line. The line is queued for the writer thread, which
    /// appends it under the day's byte cap; the queue is bounded in both records
    /// (256) and bytes (64 MiB, with one oversized record allowed when empty) and
    /// a full queue never blocks the answer it records - the record is dropped
    /// with a warning. Recording is best-effort; the answer is never held for it.
    pub(crate) fn record(&self, day: String, line: Vec<u8>) {
        if self.closed.load(Ordering::Acquire) {
            tracing::warn!("recorder: the writer is closed; dropping a record");
            return;
        }
        let bytes = line.len();
        if !self.budget.try_reserve(bytes) {
            tracing::warn!("recorder: the write queue is full; dropping a record");
            return;
        }
        if let Err(err) = self.tx.try_send(WriteJob::Record { day, line }) {
            self.budget.release(bytes);
            match err {
                TrySendError::Full(_) => tracing::warn!("recorder: the write queue is full; dropping a record"),
                TrySendError::Disconnected(_) => {
                    tracing::warn!("recorder: the writer thread has ended; dropping a record");
                }
            }
        }
    }

    /// Wait until every record filed so far is on disk: a flush job is queued
    /// behind them and acknowledged once the writer thread - which processes the
    /// channel in order - has written them. `false` says the recorder is closed
    /// or the writer thread has ended and records filed behind it are lost.
    ///
    /// The tests use it to read the store deterministically after a request.
    #[must_use]
    pub fn flush(&self) -> bool {
        if self.closed.load(Ordering::Acquire) {
            return false;
        }
        let (ack_tx, ack_rx) = channel();
        if self.tx.send(WriteJob::Flush(ack_tx)).is_err() {
            return false;
        }
        ack_rx.recv().is_ok_and(|written| written)
    }

    /// Stop the writer after every record already queued has been written: set
    /// the closed flag, file one last in-order [`WriteJob::Shutdown`] marker and
    /// wait for its acknowledgment. `true` says the queue was drained; `false`
    /// says the writer had already ended or the marker could not be filed.
    ///
    /// The server's stop path calls this after its HTTP drain (so no answer is
    /// still producing records), and the writer thread no longer keeps process
    /// exit waiting on queued records.
    #[must_use]
    pub fn shutdown(&self) -> bool {
        self.closed.store(true, Ordering::Release);
        let (ack_tx, ack_rx) = channel();
        if self.tx.send(WriteJob::Shutdown(ack_tx)).is_err() {
            return false;
        }
        ack_rx.recv().is_ok()
    }

    /// `true` once [`Recorder::shutdown`] has closed the queue.
    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::Acquire)
    }

    /// Run the retention rules once over the store and return the day-file names
    /// deleted. The public door the start-up and the hourly thread use, and the
    /// one the tests drive to prove the age and byte-cap rules.
    #[must_use]
    pub fn expire(&self) -> Vec<String> {
        store::expire(&self.store, self.config.retain_days, self.config.max_bytes)
    }

    /// Start the hourly retention thread: a detached loop that sleeps an hour and
    /// runs [`Recorder::expire`], as `recorder.py`'s `hourly_expire` daemon
    /// thread does. It ends with the process; a thread that cannot start is
    /// warned about, never fatal (recording still works, retention just waits for
    /// the next start).
    pub fn spawn_expiry_hourly(recorder: &Arc<Recorder>) {
        // A weak reference only: the hourly thread must not keep the recorder
        // (and its writer queue) alive after the server drops its last handle.
        let weak = Arc::downgrade(recorder);
        if std::thread::Builder::new()
            .name("flowtilla-recorder-expiry".to_owned())
            .spawn(move || loop {
                std::thread::sleep(EXPIRY_PERIOD);
                let Some(recorder) = weak.upgrade() else { break };
                let deleted = recorder.expire();
                if !deleted.is_empty() {
                    tracing::info!("recorder: retention deleted {} day file(s)", deleted.len());
                }
            })
            .is_err()
        {
            tracing::warn!("recorder: the hourly retention thread could not start; retention waits for the next start");
        }
    }
}
