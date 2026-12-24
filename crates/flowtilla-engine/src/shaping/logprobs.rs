//! Port of basalt @ 0db0a4faa `serve/api/logprobs.py::entry` and `serve/api/logprobs.py::Channels`.
//! `entry` and `Channels` sort each generated token's logprobs entry into
//! the thinking, the answer, or a tool call.
use super::detok::ShapeTok;
use super::parse_seam::PState;
use crate::generate::{ChannelEntry, LogprobAlt, LogprobEntry, LpChannel};
use flowtilla_models::parse::{py_strip, Event, EventKind};

/// Builds one token's logprobs entry (basalt @ 0db0a4faa `serve/api/logprobs.py::entry`).
pub fn entry<T: ShapeTok + ?Sized>(tok: &T, id: u32, lp: f64, alts: &[(i64, f64)]) -> LogprobEntry {
    fn one<T: ShapeTok + ?Sized>(tok: &T, id: u32, lp: f64) -> LogprobAlt {
        let raw = tok.token_bytes(id).unwrap_or_else(|| tok.decode(&[id]).into_bytes());
        LogprobAlt {
            token: String::from_utf8_lossy(&raw).into_owned(),
            logprob: lp,
            bytes: raw,
        }
    }

    let first = one(tok, id, lp);
    LogprobEntry {
        token: first.token,
        logprob: first.logprob,
        bytes: first.bytes,
        top_logprobs: alts
            .iter()
            .map(|&(alt_id, alt_lp)| {
                let alt_id = u32::try_from(alt_id).unwrap_or(u32::MAX);
                one(tok, alt_id, alt_lp)
            })
            .collect(),
    }
}

/// Tokens that delimit parser states without being emitted (basalt @ 0db0a4faa `serve/api/logprobs.py::_BETWEEN_TOKENS`).
const BETWEEN_TOKENS: [&str; 7] = [
    "<|message_model|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_tool_error|>",
    "<|content_invoke_tool_text|>",
    "<|end_message|>",
    "<|content_model_end_sampling|>",
];

/// Sorts generated-token logprobs entries into thinking, answer, or tool-call channels (basalt @ 0db0a4faa `serve/api/logprobs.py::Channels`).
pub struct Channels {
    thinking: bool,
    pending: Vec<LogprobEntry>,
    frame: Vec<LogprobEntry>,
    calls: u32,
    answered: bool,
    last: Option<(LpChannel, Option<u32>)>,
}

impl Channels {
    #[must_use]
    /// Creates a channel sorter (basalt @ 0db0a4faa `serve/api/logprobs.py::Channels`).
    pub fn new(thinking: bool) -> Self {
        Self {
            thinking,
            pending: Vec::new(),
            frame: Vec::new(),
            calls: 0,
            answered: false,
            last: None,
        }
    }

    /// Drops entries belonging to a parser tag (basalt @ 0db0a4faa `serve/api/logprobs.py::Channels._drop_tag`).
    fn drop_tag(&mut self, entry: Option<&LogprobEntry>) {
        if entry.is_some_and(|entry| entry.token.starts_with('<')) {
            return;
        }
        if let Some(i) = self.pending.iter().rposition(|entry| entry.token.contains('<')) {
            self.pending.truncate(i);
            return;
        }
        self.pending.clear();
    }

    /// Sorts one generated token's entry using the parser states and cut events (basalt @ 0db0a4faa `serve/api/logprobs.py::Channels.token`).
    pub fn token(
        &mut self,
        entry: Option<LogprobEntry>,
        state0: PState,
        state1: PState,
        evs: &[Event],
    ) -> Vec<ChannelEntry> {
        let mut entry = entry;
        let shows = showing_events(evs);
        if state0 == PState::Reasoning && state1 != PState::Reasoning {
            entry = None;
            if !evs
                .iter()
                .any(|ev| matches!(&ev.kind, EventKind::Reasoning) && !ev.text.is_empty())
            {
                self.pending.clear();
            }
        } else if state0 != PState::Between && state1 == PState::Between {
            if matches!(state0, PState::Content | PState::LiteralCall)
                && !evs
                    .iter()
                    .any(|ev| matches!(&ev.kind, EventKind::Content) && !ev.text.is_empty())
            {
                self.drop_tag(entry.as_ref());
            }
            entry = None;
        } else if state0 == PState::Between {
            if state1 != PState::Between {
                self.frame.clear();
                if shows.is_empty() && matches!(state1, PState::Reasoning | PState::Content) {
                    entry = None;
                }
            } else if shows.is_empty() {
                if let Some(entry) = entry {
                    if !BETWEEN_TOKENS.contains(&entry.token.as_str()) {
                        self.frame.push(entry);
                    }
                }
                return Vec::new();
            } else if !self.frame.is_empty() {
                self.pending.append(&mut self.frame);
            }
        }
        if (state0 == PState::Between || state1 == PState::Between)
            && entry
                .as_ref()
                .is_some_and(|entry| BETWEEN_TOKENS.contains(&entry.token.as_str()))
        {
            entry = None;
        }
        if let Some(entry) = entry {
            self.pending.push(entry);
        }
        if shows.is_empty() {
            return Vec::new();
        }
        let out = self.flush(shows[0].kind, None);
        for ev in evs {
            if matches!(&ev.kind, EventKind::ToolCall) {
                self.calls += 1;
            }
        }
        out
    }

    /// Flushes the final parser events (basalt @ 0db0a4faa `serve/api/logprobs.py::Channels.finish`).
    pub fn finish(&mut self, evs: &[Event]) -> Vec<ChannelEntry> {
        let shows = showing_events(evs);
        if !shows.is_empty() {
            if !self.frame.is_empty() {
                self.pending.append(&mut self.frame);
            }
            return self.flush(shows[0].kind, None);
        }
        self.frame.clear();
        if !self.pending.is_empty() && matches!(self.last, Some((LpChannel::Tool(_), _))) {
            let index = self.last.and_then(|(_, index)| index);
            return self.flush(EventKind::ToolCall, index);
        }
        if self.pending.is_empty() {
            Vec::new()
        } else {
            self.flush(EventKind::Content, None)
        }
    }

    /// Clears entries awaiting a channel (basalt @ 0db0a4faa `serve/api/logprobs.py::Channels`).
    pub fn clear_pending(&mut self) {
        self.pending.clear();
    }

    /// Flushes pending entries to their channel (basalt @ 0db0a4faa `serve/api/logprobs.py::Channels._flush`).
    fn flush(&mut self, kind: EventKind, index: Option<u32>) -> Vec<ChannelEntry> {
        let channel = match kind {
            EventKind::Reasoning => LpChannel::Reasoning,
            EventKind::Content => LpChannel::Content,
            EventKind::ToolCall | EventKind::ToolStart | EventKind::ToolArgs => {
                LpChannel::Tool(index.unwrap_or(self.calls))
            }
        };
        let last_index = match channel {
            LpChannel::Tool(index) => Some(index),
            LpChannel::Reasoning | LpChannel::Content => None,
        };
        let mut out = std::mem::take(&mut self.pending);
        if matches!(channel, LpChannel::Content) && self.thinking && !self.answered {
            while !out.is_empty() && py_strip(&out[0].token).is_empty() {
                out.remove(0);
            }
        }
        self.answered = self.answered || matches!(channel, LpChannel::Content);
        self.last = Some((channel, last_index));
        out.into_iter().map(|entry| ChannelEntry { channel, entry }).collect()
    }
}

fn showing_events(evs: &[Event]) -> Vec<&Event> {
    evs.iter()
        .filter(|ev| !ev.text.is_empty() || matches!(&ev.kind, EventKind::ToolStart | EventKind::ToolCall))
        .collect()
}
