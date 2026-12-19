//! The raw request's path (LE1 step 3): Python's `run_raw`
//! (`basalt @ 0db0a4faa, serve/service.py 2387-2639`) - no parser, no
//! thinking, no tools: the detokenized text with the stop strings cut
//! (`Detokenizer` + `StopMatcher`, the same pieces `shaping::stops::cut`
//! drives for a Content event). The dialect's stop ids are read BEFORE the
//! detokenizer: the end token is not part of the reply (S2494-2496) and ends
//! it with "stop". A stop-string hit also ends the reply with "stop" and
//! stops the engine (S2517-2519's `break`, then `gen.close()` below STOPs
//! it); the held tail that was not a stop comes out at the end (S2630-2632)
//! - also after the stop-id end, whose break leaves `hit` None.

use std::collections::HashMap;

use crate::shaping::detok::{Detokenizer, ShapeTok};
use crate::shaping::stops::StopMatcher;

/// The raw variant: `detok, n, finish = Detokenizer(self.tok), 0, "length"` -
/// no marks (S2399) - and the matcher of `stop_strings(sampling)` (S2400-2402).
pub(crate) struct RawSink<T: ShapeTok + 'static> {
    detok: Detokenizer<'static, T>,
    /// `n` (S2399): the sink's own count - every token after the stop-id test
    /// (S2498: `n += 1` sits behind the `break` of S2494-2496, the end token is
    /// never counted). Python's `done["completion_tokens"]` (S2633).
    n: i64,
    /// `self.stop_ids` (S2494): the dialect's stop ids, the same list the
    /// Shaper reads (`shaper_token.rs` 71).
    stop_ids: Vec<u32>,
    stops: Option<StopMatcher>,
    stop_asked: bool,
    /// the reply ended on a stop id (S2494-2496): `finish` reports "stop".
    stop_id_hit: bool,
}

impl<T: ShapeTok + 'static> RawSink<T> {
    pub(crate) fn new(tok: &'static T, stop_ids: Vec<u32>, stops: Vec<String>) -> Self {
        Self {
            // S2399: the raw path's `Detokenizer(self.tok)` carries no marks.
            detok: Detokenizer::new(tok, HashMap::new()),
            n: 0, // S2399: `n = 0`
            stop_ids,
            stops: if stops.is_empty() {
                None
            } else {
                Some(StopMatcher::new(stops))
            },
            stop_asked: false,
            stop_id_hit: false,
        }
    }

    /// One token: the stop-id test of S2494-2496 FIRST (nothing of the end
    /// token is yielded or counted), else `n += 1` (S2498), `piece =
    /// detok.push(t)` and the matcher's cut (S2499-2503); a hit asks for the
    /// engine stop (S2517-2519's `break` + `gen.close()`).
    pub(crate) fn push(&mut self, id: u32) -> String {
        if self.stop_ids.contains(&id) {
            self.stop_asked = true;
            self.stop_id_hit = true;
            return String::new();
        }
        self.n += 1; // S2498: behind the stop-id break - the end token is not counted.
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

    /// The held tail released at the end when it was not a stop (S2630-2632:
    /// the stop-id end leaves `hit` None, so its held tail comes out too; the
    /// detokenizer's tail is never flushed), whether a stop - a hit or a
    /// stop id - ended the reply with "stop" (S2495/S2518/S2636), the stop
    /// STRING that hit (IR-1): Python sets `done["stop_sequence"]` only when
    /// `stops.hit is not None` (`serve/service.py` 2635-2636), so a stop-id
    /// end reports none - and the sink's own `n` (IR-12: Python's
    /// `done["completion_tokens"] = n` of S2633, the count of S2498 that never
    /// took the end token, S2494-2497).
    pub(crate) fn finish(mut self) -> (String, bool, Option<String>, i64) {
        let stop_sequence = self.stops.as_ref().and_then(|s| s.hit()).map(str::to_owned);
        let hit = stop_sequence.is_some();
        let tail = match self.stops.as_mut() {
            Some(stops) if !hit => stops.flush(),
            _ => String::new(),
        };
        (tail, hit || self.stop_id_hit, stop_sequence, self.n)
    }
}
