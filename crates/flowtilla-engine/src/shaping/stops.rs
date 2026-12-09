//! The stop strings that cut the answer: the `StopMatcher` of
//! `BASALT/serve/util/text.py` (T108-140), the `cut` closure of
//! `Service.run` in `BASALT/serve/service.py` (S1751-1764) and the held tail
//! released after the last batch (S2377-2378).
//!
//! Everything here is CHAR-based exactly as the Python: `str.find`, the
//! slicing and the hold-back count all count code points, so the multi-byte
//! cases (é, 中, 😀) cut where the Python cuts. The API-layer validation of
//! the request's `stop` / `stop_sequences` (`stop_strings`, T89-105:
//! `OPENAI_MAX_STOP` = 4, empties dropped, `ValueError` on a bad shape) is
//! not ported here - an empty stop string never reaches the matcher, which
//! debug-asserts that.

use std::cmp::min;

use flowtilla_models::parse::{Event, EventKind};

/// The answer cut at the first stop string, holding back only a tail that
/// could start one (`StopMatcher`, T108-140).
#[derive(Debug, Clone)]
pub struct StopMatcher {
    stops: Vec<String>,
    held: String,
    hit: Option<String>,
}

impl StopMatcher {
    /// A matcher over `stops` (T111). The caller has dropped the empty ones:
    /// `stop_strings` (T89-105) does that at the API layer.
    #[must_use]
    pub fn new(stops: Vec<String>) -> Self {
        debug_assert!(
            stops.iter().all(|s| !s.is_empty()),
            "an empty stop string never reaches the matcher (stop_strings, T89-105)"
        );
        Self {
            stops,
            held: String::new(),
            hit: None,
        }
    }

    /// The text safe to send (T113-136): `""` for good once `hit` is set;
    /// else `held + text` is searched for every stop and the earliest char
    /// index wins, a tie going to the first listed (the strict `<` of
    /// T118-121). On a match the text before it is returned and `hit` is set;
    /// otherwise the longest end of the buffer that is a proper prefix of a
    /// stop is held back - at most `len(s) - 1` chars of it (T125-131), so a
    /// complete stop is never held, only a possible start of one.
    pub fn push(&mut self, text: &str) -> String {
        if self.hit.is_some() {
            return String::new();
        }
        let buf: Vec<char> = self.held.chars().chain(text.chars()).collect();
        let mut first: Option<(usize, usize)> = None;
        for (n, s) in self.stops.iter().enumerate() {
            let needle: Vec<char> = s.chars().collect();
            if let Some(i) = find_first(&buf, &needle) {
                if first.is_none_or(|(j, _)| i < j) {
                    first = Some((i, n));
                }
            }
        }
        if let Some((i, n)) = first {
            self.held.clear();
            self.hit = Some(self.stops[n].clone());
            return buf[..i].iter().collect();
        }
        let nbuf = buf.len();
        let mut keep = 0_usize;
        for s in &self.stops {
            let chars: Vec<char> = s.chars().collect();
            let mut k = min(chars.len().saturating_sub(1), nbuf);
            while k > keep {
                if buf[nbuf - k..] == chars[..k] {
                    keep = k;
                    break;
                }
                k -= 1;
            }
        }
        self.held = buf[nbuf - keep..].iter().collect();
        buf[..nbuf - keep].iter().collect()
    }

    /// The held tail, released and cleared (T137-140).
    pub fn flush(&mut self) -> String {
        std::mem::take(&mut self.held)
    }

    /// The stop string that matched, if any (`self.hit`).
    #[must_use]
    pub fn hit(&self) -> Option<&str> {
        self.hit.as_deref()
    }

    /// The tail held back, not yet known to be a stop or not (`self.held`).
    #[must_use]
    pub fn held(&self) -> &str {
        &self.held
    }
}

/// The index of the first occurrence of `needle` in `hay` (Python's
/// `str.find` on chars), `None` if absent. A needle of 0 chars finds 0, as
/// Python's `find("")` does; the matcher's contract keeps that case out.
fn find_first(hay: &[char], needle: &[char]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

/// The events with the answer text cut at a stop string (`cut`,
/// S1751-1764): without a matcher the events are unchanged; once `hit` is
/// set the rest of the batch is dropped ("nothing after the stop string",
/// S1756-1757); only a `content` event's text goes through the matcher, and
/// its non-empty result is emitted as a fresh `content` event; any other
/// event first flushes the held tail as `content` - a stop string does not
/// span a tool call or thinking (S1764) - and is then emitted itself.
#[must_use]
pub fn cut(stops: Option<&mut StopMatcher>, evs: Vec<Event>) -> Vec<Event> {
    let Some(stops) = stops else {
        return evs;
    };
    let mut out = Vec::new();
    for ev in evs {
        if stops.hit.is_some() {
            break;
        }
        if ev.kind == EventKind::Content {
            let text = stops.push(&ev.text);
            if !text.is_empty() {
                out.push(Event {
                    kind: EventKind::Content,
                    text,
                    call: None,
                });
            }
            continue;
        }
        let held = stops.flush();
        if !held.is_empty() {
            out.push(Event {
                kind: EventKind::Content,
                text: held,
                call: None,
            });
        }
        out.push(ev);
    }
    out
}

/// The held tail after the last cut (S2377-2378): nothing matched and a tail
/// is held, so it was not a stop string - emit it as `content`; nothing
/// otherwise.
#[must_use]
pub fn finish_stops(stops: Option<&mut StopMatcher>) -> Option<Event> {
    let stops = stops?;
    if stops.hit.is_none() && !stops.held.is_empty() {
        Some(Event {
            kind: EventKind::Content,
            text: stops.flush(),
            call: None,
        })
    } else {
        None
    }
}
