//! The tool-call tally behind [`DoneInfo::tool_calls_whole`](super::shaper::DoneInfo):
//! `serve/api/openai.py` L131-L148 (basalt @ 0db0a4faa) counts the tool-call
//! events the reply yields, after the stop cut, and calls the reply whole when
//! at least one call was made and every call that streamed (`tool_start`) also
//! got its closing `tool_call`.

use std::collections::HashSet;

use flowtilla_models::parse::{Event, EventKind};

/// The counted half of `serve/api/openai.py` L131-L148: `calls`, `streamed`
/// and `finished` as one tally the Shaper notes with every event batch it
/// hands the driver.
#[derive(Debug, Default)]
pub(crate) struct CallTally {
    /// `calls`: streamed call openings plus whole calls that never streamed.
    calls: usize,
    /// `streamed`: the ids of the calls that had a `tool_start`.
    streamed: HashSet<String>,
    /// `finished`: the ids of the streamed calls that got their `tool_call`.
    finished: HashSet<String>,
}

impl CallTally {
    /// One event batch through the Python branches (L131-L144): a `tool_start`
    /// opens and counts a call; `tool_args` counts nothing; a `tool_call` of a
    /// streamed id finishes it; a `tool_call` of an id that never streamed is
    /// a whole call counted once. An event with no `call` is skipped.
    ///
    /// Deliberate deviation: a `tool_start`/`tool_call` event whose `call` is
    /// `None` is skipped here, where Python reads `ev.call.id` and would raise
    /// (serve/api/openai.py 132, 137) - this crate's parser never yields such
    /// an event, so nothing observable differs.
    pub(crate) fn note(&mut self, events: &[Event]) {
        for ev in events {
            if ev.kind == EventKind::ToolStart {
                if let Some(call) = &ev.call {
                    self.streamed.insert(call.id.clone());
                    self.calls += 1; // L132: streamed[ev.call.id] = calls; calls += 1
                }
            } else if ev.kind == EventKind::ToolCall {
                if let Some(call) = &ev.call {
                    if self.streamed.contains(&call.id) {
                        self.finished.insert(call.id.clone()); // L137
                    } else {
                        self.calls += 1; // L139-144: a whole call that never streamed
                    }
                }
            } // L135: tool_args counts nothing; the text kinds and a call-less event are skipped
        }
    }

    /// `whole` (L148): `calls and streamed.keys() <= finished` - at least one
    /// call, and every streamed call closed.
    #[must_use]
    pub(crate) fn whole(&self) -> bool {
        self.calls > 0 && self.streamed.is_subset(&self.finished)
    }
}
