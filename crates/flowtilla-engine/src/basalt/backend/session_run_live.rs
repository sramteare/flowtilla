//! One live request (the [`Live`] of [`session_run`](super::session_run), split by the 400-line
//! rule and re-exported there), its silence [`Bound`] and its pass tally [`PassTally`]
//! (`LE1b` r1b): the figures of every pass that ran, summed the way the Python sums them between
//! the passes of one request.

use crate::basalt::session::Now;
use crate::basalt::session::{Core, SessionSpec};
use crate::generate::{Delta, FinishReason, GenRequest, Producer, Timings, Usage};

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
    /// The request's two one-shot events (TG1b-2), grouped: a struct holding more than three
    /// bools is the lint's own threshold, and neither flag may be an `#[allow]` away.
    pub(super) sent: Sent,
    /// The count this request's `Counted` carried, kept when the count goes out (`act`'s Counted
    /// arm): the prompt length a reported `reused` is capped by and a decoding slot row reports
    /// (Python caps `reused` at the prompt's own count, `basalt @ 0db0a4faa serve/service.py`
    /// 1644-1645). `None` while no count has gone out. Never reset at a pass boundary.
    pub(super) counted_n: Option<u32>,
    /// The last `ReadNote::Read`'s `ms` - a Read that carries no `ms` keeps the previous value.
    /// Never reset at a pass boundary.
    pub(super) read_ms: Option<f64>,
    /// The `ReadNote::Cached { n }` of the request as the engine wrote it, UNCAPPED: Python's
    /// `pp["cache"]` is the LAST resume of the current run (`_note_resume` overwrites it and
    /// `_reset_read` empties it per run, `basalt @ 0db0a4faa serve/service.py` 2138-2140), so every
    /// Cached figure taken while no token-carrying Delta has gone out REPLACES the last one, and the
    /// first Delta that carries a token takes it for good. The cap (Python's `min(int(...),
    /// len(ids))`, S2138-2140) is applied by [`prompt_len`] at that first Delta. Never reset at a
    /// pass boundary.
    pub(super) reused_raw: Option<u32>,
    /// The last `ReadNote::Read`'s `read`: the prompt tokens read so far, the engine's own
    /// progress figure (`serve/service.py` 1162-1163). Never reset at a pass boundary.
    pub(super) prefill_done: Option<u32>,
    /// The tokens the request's CURRENT pass has delivered: `act`'s Token arm raises it by one at
    /// every token the pass delivers, whatever line carried it (a `BT` window's id, a solo run's
    /// `T`), and the pass end sets it back to 0. These are the tokens a finished pass's `windows`
    /// figure is summed with (`basalt @ 0db0a4faa serve/service.py` 2116-2121, 2543-2546:
    /// `window_tokens += n - n_pass0`, every token the pass delivered), never the core's snapshot.
    pub(super) pass_tokens: u32,
    /// Whether this request got its first token, empty Delta or not: Python calls `_note` for
    /// EVERY token (`basalt @ 0db0a4faa serve/service.py` 2022, 2234) and `_note` freezes
    /// `first_token`, `prompt_ms` and `reused` at the first one (1637-1645), even while a
    /// buffering shaper holds the text back. From here on the read figures stop moving; the
    /// first token-carrying Delta still carries them.
    pub(super) token_seen: bool,
    /// The FINISHED passes' windows and the tokens those passes delivered: `windows` is a finished
    /// pass `DONE`/`BDONE`'s own figure and `window_tokens` what that pass delivered
    /// ([`pass_tokens`](Self::pass_tokens)), and a pass whose DONE carries no `windows` figure
    /// adds nothing to either (the gate of `serve/service.py` 2116-2121).
    pub(super) win_done: (u32, u32),
    /// The run in progress, snapshotted at every delivered token from the core's
    /// [`Core::window_stats`]; back to `(0, 0)` at a pass end, as a new pass's core starts there.
    pub(super) win_run: (u32, u32),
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
        // The finished pass's window figures join the request's sums (TG1b-2) behind the ONE gate
        // Python puts them behind (`basalt @ 0db0a4faa serve/service.py` 2116-2121 and
        // 2543-2546, `if windows:`): ONLY when that pass's `DONE`/`BDONE` carries a truthy
        // `windows` figure do the WINDOWS (its own figure, `serve/service.py` 1164-1167, never the
        // core's running counter) and the TOKENS the pass DELIVERED (`pass_tokens`, its `n -
        // n_pass0` - a solo run's tokens and a token outside any `BT` line delivered all the same,
        // where the core's last snapshot would read 0) join the sums. A pass whose DONE carries no
        // windows adds nothing to either. The run in progress is over with the pass: a new pass's
        // core starts at `(0, 0)`.
        let windows = last.windows.map_or(0, whole);
        if windows > 0 {
            self.win_done.0 = self.win_done.0.saturating_add(windows);
            self.win_done.1 = self.win_done.1.saturating_add(self.pass_tokens);
        }
        self.pass_tokens = 0;
        self.win_run = (0, 0);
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
            let usage = counted(self.passes.usage_at(end.reasoning_tokens), end.completion_tokens);
            // IR-1: the stop string that ended the reply rides on the Done (S2383).
            self.producer.delta(&end.delta).ok();
            let finish = self.reported(end.finish);
            self.producer
                .done_stopped(finish, usage, self.passes.timings(), end.stop_sequence);
        }
    }

    /// A cancel or a leaving raised between two passes: no next pass starts (the Python's cancel
    /// `Event` is polled before the next `generate`, S2073) and the request ends as a cancelled
    /// one does today - the sink's `finish` with the engine's `Cancel`, its tail delta, the ONE
    /// `Done` of the tallied figures.
    pub(super) fn finish_between_passes(&mut self) {
        let end = self.sink.finish(FinishReason::Cancel);
        let usage = counted(self.passes.usage_at(end.reasoning_tokens), end.completion_tokens);
        self.producer.delta(&end.delta).ok();
        let finish = self.reported(end.finish);
        self.producer
            .done_stopped(finish, usage, self.passes.timings(), end.stop_sequence);
        self.producer.end();
    }

    /// The finish the reply reports (`LE1b` r1d F2, stop table S7/S8/B7/B8): a cancel raised
    /// while a sink-stopped pass still drained wins over the sink's own finish - the stop
    /// string's `stop` included (basalt @ 0db0a4faa, serve/service.py L2274-2275 `if
    /// cancel.is_set(): finish = "cancel"`). The stop string itself still rides on the Done:
    /// L2382-2383 set `done["stop_sequence"]` whenever `stops.hit` is set, whatever the finish.
    /// Only after the sink's stop: the producer's cancel bit is also raised by a full token
    /// channel (`Producer::delta`), which Python has no counterpart for, and a run that ended on
    /// its own keeps the engine's finish (`la4_fb5`, see `pass_done`).
    fn reported(&self, sink: FinishReason) -> FinishReason {
        if self.sink_stop && self.producer.cancelled() {
            FinishReason::Cancel
        } else {
            sink
        }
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
/// the LAST pass's DONE with `decode_ms`/`generated` REPLACED by the sums over the passes, and
/// `reused`/`prompt_ms` REPLACED by `reused0`/`prompt_ms0` only when `reused0` was set AND the
/// last DONE carries a `reused` (L2291-2294); `prompt_tokens` is the original prompt's count
/// (S2381 `len(ids)`).
///
/// | final field       | this tally                                                  | Python line  |
/// |-------------------|-------------------------------------------------------------|--------------|
/// | `completion`      | the SUM of every pass's `generated`                          | S2126        |
/// | `generate_ms`     | the SUM of every pass's `decode_ms`                          | S2125        |
/// | `prompt_tokens`   | the FIRST pass's `prompt_tokens`                             | S2381        |
/// | `cached`          | `reused0` (first REPORTED `reused`, clamped by `len(ids)`) when set and the last DONE has one, else the last DONE's own | S2138-2140, S2291-2292 |
/// | `prompt_ms`       | `prompt_ms0` (that same run's) under the same rule, else the last DONE's own | S2141, S2293-2294 |
///
/// `ids` is the REQUEST's prompt (L1895 `prompt, thought = ids, 0`; the passes extend `prompt`,
/// never `ids`), so the clamp is the first pass's prompt count (`LE1b` r1d T2). With one pass
/// every line answers that pass's own figure: the tally is today's single `DONE`.
#[derive(Debug, Default)]
pub(super) struct PassTally {
    completion: u32,
    prompt_tokens: Option<u32>,
    generate_ms: f64,
    /// Python's `reused0`: the first REPORTED `reused`, clamped (S2138-2140).
    reused0: Option<u32>,
    /// Python's `prompt_ms0`: the `prompt_ms` of that same run (S2141).
    prompt_ms0: Option<f64>,
    /// The last DONE's own `reused` and `prompt_ms`, as the engine wrote them.
    last_reused: Option<i64>,
    last_prompt_ms: Option<f64>,
}

impl PassTally {
    /// One ended pass: its figures join the sums (its own are what [`cost_of`] read from its
    /// DONE line), and the DONE line's `reused`/`prompt_ms` fields as the engine wrote them -
    /// `None` where the line carried none (`LE1b` r1c F4).
    pub(super) fn note(&mut self, usage: &Usage, timings: &Timings, reused: Option<i64>, prompt_ms: Option<f64>) {
        self.completion = self.completion.saturating_add(usage.completion_tokens);
        self.prompt_tokens = Some(self.prompt_tokens.unwrap_or(usage.prompt_tokens));
        self.generate_ms += timings.generate_ms;
        self.last_reused = reused;
        self.last_prompt_ms = prompt_ms;
        if self.reused0.is_none() {
            if let Some(reused) = reused {
                let ids = self.prompt_tokens.unwrap_or(0);
                self.reused0 = Some(u32::try_from(reused.max(0)).unwrap_or(u32::MAX).min(ids));
                self.prompt_ms0 = prompt_ms;
            }
        }
    }

    /// Whether `reused0` replaces the last DONE's figures (S2291 `if reused0 is not None and
    /// last.get("reused") is not None`).
    fn replaced(&self) -> bool {
        self.reused0.is_some() && self.last_reused.is_some()
    }

    /// The one `Usage` the reply's `Done` reports, with the sink's reasoning count (IR-2).
    #[must_use]
    pub(super) fn usage_at(&self, reasoning_tokens: u32) -> Usage {
        let cached = if self.replaced() {
            self.reused0
        } else {
            self.last_reused
                .map(|reused| u32::try_from(reused.max(0)).unwrap_or(u32::MAX))
        };
        Usage {
            prompt_tokens: self.prompt_tokens.unwrap_or(0),
            completion_tokens: self.completion,
            cached_tokens: cached.unwrap_or(0),
            reasoning_tokens,
        }
    }

    /// The one `Timings` the reply's `Done` reports.
    #[must_use]
    pub(super) fn timings(&self) -> Timings {
        let prompt_ms = match self.prompt_ms0 {
            Some(first) if self.replaced() => Some(first),
            _ => self.last_prompt_ms,
        };
        Timings {
            prompt_ms: prompt_ms.unwrap_or(0.0),
            generate_ms: self.generate_ms,
        }
    }
}

/// IR-12: Python's `done["completion_tokens"]` is the loop's own `n`, not the engine's
/// `generated` (basalt @ 0db0a4faa, serve/service.py S2381 chat / S2633 raw, the stop-id
/// rule of S2494-2497); the sink's `None` keeps the tallied engine count.
fn counted(mut usage: Usage, completion_tokens: Option<u32>) -> Usage {
    if let Some(n) = completion_tokens {
        usage.completion_tokens = n;
    }
    usage
}

/// The request's own prompt length in tokens from the ids the session holds (TG1b-2): the
/// `Prompt::Tokens` count, the figure Python clamps a reported `reused` by as a LAST resort
/// (`basalt @ 0db0a4faa serve/service.py` L2140 `min(int(run_last["reused"]), len(ids))`, `ids` being
/// the REQUEST's prompt, L1895). `None` for a prompt the session holds no ids for - a text or
/// message prompt the engine tokenizes itself, whose length is the count the engine reported
/// ([`prompt_len`]).
#[must_use]
pub(super) fn ending_prompt_len(request: &GenRequest) -> Option<u32> {
    match &request.input {
        crate::generate::Prompt::Tokens(ids) => Some(u32::try_from(ids.len()).unwrap_or(u32::MAX)),
        crate::generate::Prompt::Text(_) | crate::generate::Prompt::Messages(_) => None,
    }
}

/// The prompt length the adapter's two figures read (TG1b-2): the count the request's `Counted`
/// carried when there is one, else the request's own token length, else `None` - a prompt whose
/// length nobody knows caps nothing and reports no prefill. Python caps a reported `reused` at the
/// prompt's own count (`basalt @ 0db0a4faa serve/service.py` 1644-1645), and a text prompt's length
/// IS the engine's count, never the `0` a session holding no ids would give.
#[must_use]
pub(super) fn prompt_len(req: &RequestSide) -> Option<u32> {
    req.counted_n.or_else(|| ending_prompt_len(&req.request))
}

/// The two events a request owes exactly once, however many passes it runs (TG1b-2). Neither
/// is ever reset at a pass boundary: they move whole to the next pass's core.
#[derive(Debug, Default)]
pub(super) struct Sent {
    /// Whether this request's `Counted` went out (`act`'s Counted arm): ONCE per REQUEST, so a
    /// second pass's `PT` never sends another - the producer's own refusal is not what holds it
    /// (Python's `tokens_known(prompt)`, `basalt @ 0db0a4faa serve/service.py` 1630).
    pub(super) counted_sent: bool,
    /// Whether a Delta that carried a token went out: the FIRST non-empty Delta takes the
    /// request's `prompt_ms` and `reused` (Python's `_note`, `serve/service.py` 1637-1645).
    pub(super) first_sent: bool,
}

/// An engine figure as the trait's count (TG1b-2): never negative, never over `u32::MAX`.
#[must_use]
pub(super) fn whole(raw: i64) -> u32 {
    u32::try_from(raw.max(0)).unwrap_or(u32::MAX)
}

/// Whether a Delta carries a token (TG1b-2): text, reasoning or a tool-call fragment. `sink.push`
/// hands an empty Delta back while the shaper still holds the text, and that one is not the
/// request's first.
#[must_use]
pub(super) fn carries_a_token(delta: &Delta) -> bool {
    !delta.content.is_empty() || !delta.reasoning.is_empty() || !delta.tool_calls.is_empty()
}

/// Python's `round(ms, 1)` of a prompt read (`basalt @ 0db0a4faa serve/service.py` 1637-1643).
#[must_use]
pub(super) fn round_ms(ms: f64) -> f64 {
    (ms * 10.0).round() / 10.0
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

    /// `LE1b` r1d T2: the report's figure is clamped by the REQUEST's own prompt (basalt @
    /// 0db0a4faa, serve/service.py L2140 `min(int(run_last["reused"]), len(ids))` - `ids` is the
    /// request's prompt, L1895 `prompt, thought = ids, 0`; later passes extend `prompt`, never
    /// `ids`), not by the prompt plus what the passes generated.
    #[test]
    fn a_reported_reused_is_clamped_by_the_requests_prompt() {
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
        assert_eq!(tally.usage_at(0), usage(3, 8, 3), "min(11, len(ids) = 3)");
    }

    /// `LE1b` r1d T1: with no pass reporting a reused prefix, `reused0` stays `None` and the
    /// final figures are the LAST DONE's own (basalt @ 0db0a4faa, serve/service.py L2287-2294:
    /// `last` is the engine's last DONE, and only `if reused0 is not None` does
    /// `prompt_ms0` replace its `prompt_ms`).
    #[test]
    fn without_a_reported_reused_the_last_dones_prompt_ms_stands() {
        let mut tally = PassTally::default();
        tally.note(
            &usage(3, 8, 0),
            &Timings {
                prompt_ms: 4.0,
                generate_ms: 10.0,
            },
            None,
            Some(4.0),
        );
        tally.note(
            &usage(13, 3, 0),
            &Timings {
                prompt_ms: 9.0,
                generate_ms: 5.0,
            },
            None,
            Some(9.0),
        );
        assert_eq!(
            tally.timings().prompt_ms,
            9.0,
            "pass 2's own DONE prompt_ms (L2287-2294)"
        );
        assert_eq!(tally.usage_at(0).cached_tokens, 0, "no DONE reported a reused prefix");
    }

    /// A pass that reports nothing leaves the tally unreplied.
    #[test]
    fn a_pass_that_reports_nothing_leaves_no_reused() {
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
