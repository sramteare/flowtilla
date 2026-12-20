//! The write side of the owner's stdin (the H2 split of [`owner`](super),
//! the 400-line rule): the job queue to the writer thread, the thread that
//! drains it over a duplicated handle to the engine's stdin, and the count
//! of writes still on their way - so a body an engine will not read parks
//! that thread only.
//!
//! Python's writes run on the CALLER's thread (`close` writes QUIT where its
//! caller stands, `basalt @ 0db0a4faa, serve/engine/process.py` P2208) and
//! its ends never wait behind a write: a failed QUIT write falls to
//! `terminate()` (P2212-2213) and `_kill_silent`'s `proc.kill()` (P2178) is a
//! plain call. This module is what makes the port's single command door
//! agree with that: the owner hands every [`Command::WriteLine`](super::Command::WriteLine)
//! here and keeps serving stops.

use std::fs::File;
use std::io::Write;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

use rustix::fd::AsFd;
use tokio::sync::oneshot;

use crate::process::spawn::Supervised;

/// The stdin job of the writer thread.
pub(crate) enum StdinJob {
    /// One protocol write: the wrote-or-not answer goes out from the writer
    /// thread (a closed stdin is `false`, as the Python's `except OSError:
    /// pass`, process.py:490-491).
    Write {
        /// The bytes to write, header newline included when there is a header.
        bytes: Vec<u8>,
        /// Where the wrote-or-not answer goes.
        reply: oneshot::Sender<bool>,
    },
    /// Close stdin: the EOF the engine must see before shutdown (P2203).
    Close,
}

/// The owner's write side: the job sender, the count of writes still in
/// flight, and the writer thread carrying them.
pub(crate) struct WriteSide {
    /// The writer thread's job queue; disconnected when no writer is left.
    jobs: Sender<StdinJob>,
    /// Writes handed over and not yet carried out: the ladder's sign that a
    /// QUIT written now could not overtake the body already filling the pipe.
    pending: Arc<AtomicU64>,
}

impl WriteSide {
    /// Start the writer thread over a duplicated handle to the child's
    /// stdin (rustix `dup` of the pipe fd, taken as a `File`). A stdin that
    /// cannot be duped, and a thread that cannot start (its closure - and
    /// with it the queue's receiving half - drops), leave the sender
    /// disconnected: every later write answers `false`, exactly as a closed
    /// stdin does.
    pub(crate) fn start(
        child: &mut Supervised,
        writer_name: String,
        wire_tap: Option<Arc<super::super::wire_tap::WireTap>>,
    ) -> Self {
        let (jobs, jobs_rx) = channel::<StdinJob>();
        let pending = Arc::new(AtomicU64::new(0));
        let handle = child
            .stdin_mut()
            .and_then(|stdin| rustix::io::dup(stdin.as_fd()).ok())
            .map(File::from);
        match handle {
            Some(clone) => {
                let carried = Arc::clone(&pending);
                let _ = std::thread::Builder::new()
                    .name(writer_name)
                    .spawn(move || stdin_writer(clone, &carried, jobs_rx, wire_tap.as_ref()));
            }
            None => drop(jobs_rx),
        }
        Self { jobs, pending }
    }

    /// Hand one [`Command::WriteLine`](super::Command::WriteLine) to the
    /// writer thread; the wrote-or-not answer goes out from there.
    pub(crate) fn forward(&self, bytes: Vec<u8>, reply: oneshot::Sender<bool>) {
        self.pending.fetch_add(1, Ordering::AcqRel);
        if let Err(job) = self.jobs.send(StdinJob::Write { bytes, reply }) {
            self.pending.fetch_sub(1, Ordering::AcqRel);
            if let StdinJob::Write { reply, .. } = job.0 {
                let _ = reply.send(false);
            }
        }
    }

    /// Close the writer's half of the stdin: the EOF the engine must see
    /// before shutdown (P2203).
    pub(crate) fn close(&self) {
        let _ = self.jobs.send(StdinJob::Close);
    }

    /// True while a write is still on its way to the engine.
    pub(crate) fn busy(&self) -> bool {
        self.pending.load(Ordering::Acquire) > 0
    }
}

/// The writer thread: drains [`StdinJob`]s until the owner returns (its
/// sender drops, the queue disconnects, and the handle - closing stdin -
/// drops with the thread). The writes are the Python's caller-thread writes
/// (P2208): an engine that stopped reading parks a big body here and only
/// here, and the parked write ends with the child (`EPIPE`) exactly as
/// Python's blocked writer thread ends when another thread's kill lands
/// (P2178).
fn stdin_writer(
    stdin: File,
    pending: &AtomicU64,
    jobs: Receiver<StdinJob>,
    wire_tap: Option<&Arc<super::super::wire_tap::WireTap>>,
) {
    let mut stdin = Some(stdin);
    for job in jobs {
        match job {
            StdinJob::Write { bytes, reply } => {
                // Record before the write, so the record always
                // precedes the engine's reply; `write_record` holds
                // the tap lock only for its own write, never across
                // the pipe write below.
                if let Some(tap) = wire_tap {
                    tap.stdin(&bytes);
                }
                let written = stdin
                    .as_mut()
                    .is_some_and(|stdin| stdin.write_all(&bytes).and_then(|()| stdin.flush()).is_ok());
                if !written {
                    if let Some(tap) = wire_tap {
                        tap.stdin_write_failed();
                    }
                }
                pending.fetch_sub(1, Ordering::AcqRel);
                let _ = reply.send(written);
            }
            StdinJob::Close => drop(stdin.take()),
        }
    }
}
