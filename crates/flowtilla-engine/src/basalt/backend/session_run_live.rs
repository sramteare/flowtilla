//! One live request (the [`Live`] of [`session_run`](super::session_run), split by the 400-line
//! rule and re-exported there), its silence [`Bound`] and its pass tally [`PassTally`]
//! (`LE1b` r1b): the figures of every pass that ran, summed the way the Python sums them between
//! the passes of one request.

use crate::basalt::session::Now;
use crate::basalt::session::{Core, SessionSpec};
use crate::generate::{FinishReason, GenRequest, Producer, Timings, Usage};

use super::session_map::{cost_of, pass_spec_of};
use super::session_task::TokenSink;

/// One live request: its core, the sink its tokens travel through (ONE sink for all its passes),
/// its producer, and the request whose next pass waits on this core's drain.
pub(super) struct Live {
    pub(super) core: Box<dyn Core + Send>,
    pub(super) sink: Box<dyn TokenSink>,
    pub(super) producer: Producer,
    /// The stops already handed to this core (the bits of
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
    /// (where this flag is read) hands the core its `Input::Cancel`; the stop lives inside
    /// the task, so the outside watch `undelivered` neither sees it nor needs to. Per pass.
    pub(super) sink_stop: bool,
    /// The request itself, cloned when it started: the words of a pass are made from it
    /// ([`pass_spec_of`]), as the Python's loop keeps its `prompt`/`cap`/`sampling` across passes.
    pub(super) request: GenRequest,
    /// What the passes that ended have cost (their figures are the one `Done`'s).
    pub(super) passes: PassTally,
    /// The pass waiting for this core's drain (`LE1b` r1b): set when the sink's `next_pass` said
    /// `Some`, taken when the finished core is replaced by the new pass's one.
    pub(super) next: Option<SessionSpec>,
}

impl Live {
    /// A pass ended with the engine's own `DONE` (`LE1b` r1b, Python S2105-2128 + S2236-2270):
    /// the figures join the tally, then the sink decides. `Some` words run another GEN on the
    /// same sink and stream - this is Python's `gen.close()` (S2105-2112): the pass went to its
    /// DONE already, and `close()` drained it - so neither `finish` nor the producer's end is
    /// owed yet. `None` is today's end: the reply ends with the ONE `Done` of the tallied
    /// figures. An unbuildable next spec is the request's error, ending it as any other spec
    /// error does.
    pub(super) fn pass_done(&mut self, last: &crate::basalt::wire::Last) {
        let (engine_finish, usage, timings) = cost_of(last);
        self.passes.note(&usage, &timings);
        // Neither branch calls `producer.end` here: `finish` ends the producer exactly when no
        // next pass is waiting (`next` is `None`), and leaves it open when one is.
        if let Some(words) = self.sink.next_pass(engine_finish) {
            match pass_spec_of(&self.request, &words) {
                Err(error) => self.producer.error(error),
                Ok(spec) => self.next = Some(spec),
            }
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
/// | `cached`          | the FIRST pass's `reused`                    | S2291       |
/// | `prompt_ms`       | the FIRST pass's `prompt_ms`                 | S2293       |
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
    /// DONE line).
    pub(super) fn note(&mut self, usage: &Usage, timings: &Timings) {
        self.completion = self.completion.saturating_add(usage.completion_tokens);
        self.prompt_tokens = Some(self.prompt_tokens.unwrap_or(usage.prompt_tokens));
        self.cached = Some(self.cached.unwrap_or(usage.cached_tokens));
        self.generate_ms += timings.generate_ms;
        self.prompt_ms = Some(self.prompt_ms.unwrap_or(timings.prompt_ms));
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
