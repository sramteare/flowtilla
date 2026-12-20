//! EU2 step B: the two engine-reply counters of one [`BasaltBackend`](super::life::BasaltBackend) -
//! `malformed`, a reply the wire reader recognised by its word but could not read, and `unknown_word`,
//! an unparsed line whose first word looks like a protocol word the router does not know.
//!
//! Atomics behind an `Arc`, never reset: the counters belong to the MODEL, not to one engine
//! process, so a respawn (a promoted engine that keeps failing) shows a rising number - the rollback
//! signal reads it later. The session task writes `malformed` (its `End::Error` is the request's end,
//! once per failed request) and the owner thread writes `unknown_word` (where a `LogUnparsed` line is
//! written), both from threads the backend's own readers do not run on - the workspace bans locks
//! (plan §7), the same reason [`Tm9`](crate::basalt::metrics_agg::Tm9) is atomics.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::backend::NotUnderstood;

/// The two counters of one model, as atomics.
#[derive(Debug, Default)]
pub struct Counters {
    malformed: AtomicU64,
    unknown_word: AtomicU64,
}

impl Counters {
    /// One reply the reader recognised but could not read reached a request's end.
    pub fn note_malformed(&self) {
        self.malformed.fetch_add(1, Ordering::SeqCst);
    }

    /// One unparsed line whose first word looks like a protocol word was written to the log.
    pub fn note_unknown_word(&self) {
        self.unknown_word.fetch_add(1, Ordering::SeqCst);
    }

    /// The pair as it stands, for [`EngineView::not_understood`](crate::backend::EngineView::not_understood).
    #[must_use]
    pub fn snapshot(&self) -> NotUnderstood {
        NotUnderstood {
            malformed: self.malformed.load(Ordering::SeqCst),
            unknown_word: self.unknown_word.load(Ordering::SeqCst),
        }
    }
}

/// The cell: shared with the session task and the owner thread of every process of the model.
pub type Cell = Arc<Counters>;

/// A fresh pair of zeros for one fresh backend.
#[must_use]
pub fn new_cell() -> Cell {
    Arc::new(Counters::default())
}
