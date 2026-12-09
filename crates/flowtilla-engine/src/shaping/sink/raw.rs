//! The raw request's path (LE1 step 3): Python's `run_raw`
//! (`basalt @ 0db0a4faa, serve/service.py 2387-2639`) - no parser, no
//! thinking, no tools: the detokenized text with the stop strings cut
//! (`Detokenizer` + `StopMatcher`, the same pieces `shaping::stops::cut`
//! drives for a Content event). A stop-string hit ends the reply with
//! "stop" and stops the engine (S2508-2510: `gen.close()` below STOPs it);
//! the held tail that was not a stop comes out at the end (S2632-2633).

use std::collections::HashMap;

use crate::shaping::detok::{Detokenizer, ShapeTok};
use crate::shaping::stops::StopMatcher;

/// The raw variant: `detok, n, finish = Detokenizer(self.tok), 0, "length"`
/// and the matcher of `stop_strings(sampling)` (S2398-2402).
pub(crate) struct RawSink<T: ShapeTok + 'static> {
    detok: Detokenizer<'static, T>,
    stops: Option<StopMatcher>,
    stop_asked: bool,
}

impl<T: ShapeTok + 'static> RawSink<T> {
    pub(crate) fn new(tok: &'static T, marks: HashMap<u32, String>, stops: Vec<String>) -> Self {
        Self {
            detok: Detokenizer::new(tok, marks),
            stops: if stops.is_empty() {
                None
            } else {
                Some(StopMatcher::new(stops))
            },
            stop_asked: false,
        }
    }

    /// One token: `piece = detok.push(t)`, then the matcher's cut (S2496-2502);
    /// a hit asks for the engine stop (S2508-2510's `break` + `gen.close()`).
    pub(crate) fn push(&mut self, id: u32) -> String {
        let mut piece = self.detok.push(id);
        if let Some(stops) = self.stops.as_mut() {
            piece = stops.push(&piece);
            if stops.hit().is_some() {
                self.stop_asked = true;
            }
        }
        piece
    }

    pub(crate) fn stop_asked(&self) -> bool {
        self.stop_asked
    }

    /// The held tail released at the end when it was not a stop (S2632-2633),
    /// and whether a stop hit ended the reply (its "stop", S2509/S2636).
    pub(crate) fn finish(mut self) -> (String, bool) {
        let hit = self.stops.as_ref().is_some_and(|s| s.hit().is_some());
        let tail = match self.stops.as_mut() {
            Some(stops) if !hit => stops.flush(),
            _ => String::new(),
        };
        (tail, hit)
    }
}
