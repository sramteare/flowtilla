//! One live request (the [`Live`] of [`session_run`](super::session_run), split by the 400-line
//! rule and re-exported there), its silence [`Bound`] and its pass tally [`PassTally`]
//! (`LE1b` r1b): the figures of every pass that ran, summed the way the Python sums them between
//! the passes of one request.

use crate::basalt::session::Now;
use crate::basalt::session::{Core, SessionSpec};
use crate::generate::{FinishReason, GenRequest, Producer, Timings, Usage};

use super::session_map::{cost_of, pass_spec_of};
use super::session_task::TokenSink;

/// One live request: its core, and the request side (`RequestSide`) that can leave it before
/// the core is done. A pass's END, not the core's `finished()`, is where the request's next
/// step is decided (`LE1b` r1c F1): Python's `gen.close()` returns from the batch release at
/// "wait" (`basalt @ 0db0a4faa, serve/engine/process.py` P1214-P1265) and the loop goes on
/// while the slot drains. A core whose `req` is `None` keeps stepping to `finished()`: it
/// delivers nothing, owes no producer, and keeps its claims to the last - the lines of its
/// draining run still route to it, and its `BDONE` is what frees the slot.
pub(super) struct Live {
    pub(super) core: Box<dyn Core + Send>,
    /// The consumer's half, gone once the request's ONE `Done` has gone out while this core
    /// still has a drain to finish.
    pub(super) req: Option<RequestSide>,
}

/// Everything of a [`Live`] that speaks to the request: the ONE sink of all its passes, its
/// producer, the pass tally and the next pass waiting - and the per-pass state the stop watch
/// and the silence bounds read.
pub(super) struct RequestSide {
    pub(super) sink: Box<dyn TokenSink>,
    pub(super) producer: Producer,
    /// The stops already handed to the request's current core (the bits of
    /// [`session_run_watch`](super::session_run_watch)): its `Input::Cancel` and its
    /// `Input::ConsumerLeft` are each delivered once, the cancel first when both come. Per pass:
    /// a stop the old core got is not owed to the pass that replaces it.
    pub(super) stop_delivered: u8,
    /// The request's place in the silence bounds (R3b concern 3).
    pub(super) bound: Bound,
    /// The bound ran out and ended the stream: the core's own `End` is then swallowed, the
    /// stream has spoken its last word already.
    pub(super) stalled: bool,
    /// The sink asked to stop the engine (`wants_stop` in `act`): not a client cancel - the
    /// cancel bit stays down so the `finish` tail still reaches the stream. `deliver_stops`
    /// (where this flag is read) hands the core its `Input::ConsumerLeft` (the generator's
    /// close, `LE1b` r1c3 - not a cancel); the stop lives inside
    /// the task, so the outside watch `undelivered` neither sees it nor needs to. Per pass.
    pub(super) sink_stop: bool,
    /// The request itself, cloned when it started: the words of a pass are made from it
    /// ([`pass_spec_of`]), as the Python's loop keeps its `prompt`/`cap`/`sampling` across passes.
    pub(super) request: GenRequest,
    /// What the passes that ended have cost (their figures are the one `Done`'s).
    pub(super) passes: PassTally,
    /// The pass waiting for this pass's END (`LE1b` r1b, `LE1b` r1c F1): set when the sink's
    /// `next_pass` said `Some`, taken when the request moves to the next pass's core.
    pub(super) next: Option<SessionSpec>,
}

impl RequestSide {
    /// A pass ended with the engine's own `DONE`/`BDONE` (`LE1b` r1b, Python S2105-2128 +
    /// S2236-2270): the figures join the tally, then the sink decides. `Some` words run another
    /// GEN on the same sink and stream - this is Python's `gen.close()` (S2105-2112): the pass
    /// went to its DONE already, and `close()` drained it - so neither `finish` nor the
    /// producer's end is owed yet. `None` is today's end: the reply ends with the ONE `Done` of
    /// the tallied figures - except a reply the client cancelled or hung up while the core
    /// still drains (`draining`, the release's "wait", `LE1b` r1c3 P1214-P1215/P1240), which
    /// ends as the cancelled one through `finish_between_passes` (that ends the producer too);
    /// a FINISHED core keeps the tallied figures whatever the producer's own flag says (a dying
    /// engine's machinery cancels too - `la4_fb5`'s late `BDONE` past the EOF). An unbuildable
    /// next spec is the request's error, ending it as any other spec error does.
    pub(super) fn pass_done(&mut self, last: &crate::basalt::wire::Last, draining: bool) {
        let (engine_finish, usage, timings) = cost_of(last);
        self.passes.note(&usage, &timings, last.reused, last.prompt_ms);
        // The producer's end is owed here and in `finish`: `finish_between_passes` ends it for
        // the cancelled wait-end, and otherwise `finish` ends it exactly when no next pass is
        // waiting (`next` is `None`), leaving it open when one is.
        if let Some(words) = self.sink.next_pass(engine_finish) {
            match pass_spec_of(&self.request, &words) {
                Err(error) => self.producer.error(error),
                Ok(spec) => self.next = Some(spec),
            }
        } else if draining && (self.producer.cancelled() || self.producer.state().consumer_left()) {
            // `LE1b` r1c3: the END of a request the client cancelled (or whose consumer left)
            // while its release was still waiting for the slot's `BDONE` (P1214-P1215 cut the
            // unbounded drain short to the "wait", P1240): the reply ends as the cancelled one,
            // not with the tallied figures of a line the client stopped listening for.
            self.finish_between_passes();
        } else {
            let end = self.sink.finish(engine_finish);
            // IR-2: the engine's DONE line has no reasoning count - the sink's
            // `thinking_n` fills the usage (S2011/S2381).
            let usage = self.passes.usage_at(end.reasoning_tokens);
            // IR-1: the stop string that ended the reply rides on the Done (S2383).
            self.producer.delta(&end.delta).ok();
            self.producer
                .done_stopped(end.finish, usage, self.passes.timings(), end.stop_sequence);
        }
    }

    /// A cancel or a leaving raised between two passes: no next pass starts (the Python's cancel
    /// `Event` is polled before the next `generate`, S2073) and the request ends as a cancelled
    /// one does today - the sink's `finish` with the engine's `Cancel`, its tail delta, the ONE
    /// `Done` of the tallied figures.
    pub(super) fn finish_between_passes(&mut self) {
        let end = self.sink.finish(FinishReason::Cancel);
        let usage = self.passes.usage_at(end.reasoning_tokens);
        self.producer.delta(&end.delta).ok();
        self.producer
            .done_stopped(end.finish, usage, self.passes.timings(), end.stop_sequence);
        self.producer.end();
    }
}

/// The silence bound a live request runs under ([`SilenceBounds`](super::session_task::SilenceBounds),
/// R3b concern 3): the deadline lives in the variant, and
/// [`Task::wake`](Task::wake) sleeps to it like to a core's own deadline.
pub(super) enum Bound {
    /// The run was written and nothing of it has come back: the first token is due at `at`.
    First { at: Now },
    /// The run speaks: no gap between two of its outputs may pass `stall`, so the next one
    /// is due at `at` - and every output pushes `at` forward again.
    Stall { at: Now },
    /// The run ended, or its bound ran out.
    Over,
}

impl Bound {
    /// The deadline this bound watches, if it watches one.
    pub(super) fn deadline(&self) -> Option<Now> {
        match self {
            Self::First { at } | Self::Stall { at } => Some(*at),
            Self::Over => None,
        }
    }
}

/// What the passes of one request cost, mirrored field by field from the Python: the per-pass
/// sums (`basalt @ 0db0a4faa, serve/service.py` 2117-2128) and the final figures (2287-2295) -
/// the last pass's DONE with `decode_ms`/`generated` REPLACED by the sums over the passes, and
/// `reused`/`prompt_ms` REPLACED by the FIRST pass's `reused0`/`prompt_ms0`; `prompt_tokens` is
/// the original prompt's count (S2381 `len(ids)`).
///
/// | final field       | this tally                                  | Python line |
/// |-------------------|---------------------------------------------|-------------|
/// | `completion`      | the SUM of every pass's `generated`          | S2126       |
/// | `generate_ms`     | the SUM of every pass's `decode_ms`          | S2125       |
/// | `prompt_tokens`   | the FIRST pass's `prompt_tokens`             | S2381       |
/// | `cached`          | the FIRST REPORTED `reused`, clamped          | S2140, S2291 |
/// | `prompt_ms`       | the SAME run's `prompt_ms`                   | S2141, S2293 |
///
/// `reused`/`prompt_ms` are the Python's `reused0`/`prompt_ms0` (S2138-2142): taken from the
/// FIRST pass whose DONE REPORTED a reused prefix - a pass that reports none hands the tally
/// nothing, it does not lend its absent figure - and the report is clamped by the conversation
/// it describes, `min(reused, len(ids))`.
///
/// With one pass every line answers that pass's own figure: the tally is today's single `DONE`.
#[derive(Debug, Default)]
pub(super) struct PassTally {
    completion: u32,
    prompt_tokens: Option<u32>,
    cached: Option<u32>,
    generate_ms: f64,
    prompt_ms: Option<f64>,
}

impl PassTally {
    /// One ended pass: its figures join the sums (its own are what [`cost_of`] read from its
    /// DONE line), and the DONE line's `reused`/`prompt_ms` fields as the engine wrote them -
    /// `None` where the line carried none (`LE1b` r1c F4).
    pub(super) fn note(&mut self, usage: &Usage, timings: &Timings, reused: Option<i64>, prompt_ms: Option<f64>) {
        self.completion = self.completion.saturating_add(usage.completion_tokens);
        self.prompt_tokens = Some(self.prompt_tokens.unwrap_or(usage.prompt_tokens));
        self.generate_ms += timings.generate_ms;
        if self.cached.is_none() {
            if let Some(reused) = reused {
                let whole = self.prompt_tokens.unwrap_or(0).saturating_add(self.completion);
                self.cached = Some(u32::try_from(reused.max(0)).unwrap_or(u32::MAX).min(whole));
                self.prompt_ms = prompt_ms;
            }
        }
    }

    /// The one `Usage` the reply's `Done` reports, with the sink's reasoning count (IR-2).
    #[must_use]
    pub(super) fn usage_at(&self, reasoning_tokens: u32) -> Usage {
        Usage {
            prompt_tokens: self.prompt_tokens.unwrap_or(0),
            completion_tokens: self.completion,
            cached_tokens: self.cached.unwrap_or(0),
            reasoning_tokens,
        }
    }

    /// The one `Timings` the reply's `Done` reports.
    #[must_use]
    pub(super) fn timings(&self) -> Timings {
        Timings {
            prompt_ms: self.prompt_ms.unwrap_or(0.0),
            generate_ms: self.generate_ms,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::PassTally;
    use crate::generate::{Timings, Usage};

    fn usage(prompt: u32, completion: u32, cached: u32) -> Usage {
        Usage {
            prompt_tokens: prompt,
            completion_tokens: completion,
            cached_tokens: cached,
            reasoning_tokens: 0,
        }
    }

    /// F4 (`LE1b` r1c, basalt @ 0db0a4faa serve/service.py 2138-2142): `reused0`/`prompt_ms0`
    /// come from the FIRST pass whose DONE REPORTED a reused prefix - a pass that reports none
    /// (no `reused` field) must not hand the tally its fabricated figure.
    #[test]
    fn the_reused_and_prompt_ms_come_from_the_first_pass_that_reports_them() {
        let mut tally = PassTally::default();
        // Pass 1's engine reported neither figure.
        tally.note(
            &usage(3, 8, 0),
            &Timings {
                prompt_ms: 1.0,
                generate_ms: 100.0,
            },
            None,
            None,
        );
        // Pass 2's engine reported the reused prefix, and its own prompt read time.
        tally.note(
            &usage(13, 3, 11),
            &Timings {
                prompt_ms: 5.0,
                generate_ms: 50.0,
            },
            Some(2),
            Some(7.0),
        );
        assert_eq!(
            tally.usage_at(0),
            usage(3, 11, 2),
            "the sums, and pass 2's figure for the cached"
        );
        assert_eq!(
            tally.timings(),
            Timings {
                prompt_ms: 7.0,
                generate_ms: 150.0
            },
            "the prompt time of THAT same run (S2141)"
        );
    }

    /// The report's figure is clamped by the conversation it describes (S2140
    /// `min(int(reused), len(ids))`: the prompt plus what the earlier passes generated), and a
    /// pass that reports nothing leaves the tally unreplied.
    #[test]
    fn a_reported_reused_is_clamped_by_the_conversation_length() {
        let mut tally = PassTally::default();
        tally.note(
            &usage(3, 8, 0),
            &Timings {
                prompt_ms: 0.0,
                generate_ms: 0.0,
            },
            Some(11),
            None,
        );
        assert_eq!(tally.usage_at(0), usage(3, 8, 11), "min(11, 3 + 8)");
        let mut none = PassTally::default();
        none.note(
            &usage(3, 8, 0),
            &Timings {
                prompt_ms: 0.0,
                generate_ms: 0.0,
            },
            None,
            None,
        );
        assert_eq!(none.usage_at(0), usage(3, 8, 0), "nothing was ever reported");
        assert_eq!(none.timings().prompt_ms, 0.0);
    }
}
