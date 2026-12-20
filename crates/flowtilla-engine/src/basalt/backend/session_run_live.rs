//! One live request (the [`Live`] of [`session_run`](super::session_run), split by the 400-line
//! rule and re-exported there), its silence [`Bound`] and its pass tally [`PassTally`]
//! (`LE1b` r1b): the figures of every pass that ran, summed the way the Python sums them between
//! the passes of one request.

use std::path::PathBuf;

use crate::basalt::metrics_agg::{prompt_tokens_seen, Tm9Cell};
use crate::basalt::session::Now;
use crate::basalt::session::{Core, Prompt as SessionPrompt, SessionSpec};
use crate::generate::{Delta, FinishReason, GenRequest, Producer, Prompt, Timings, Usage, STOP_SOON};
use crate::outcome::EngineError;

use super::session_map::{cost_of, pass_spec_of};
use super::session_task::{PassStep, TokenSink};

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
/// The sink's asks of the engine for one pass: the hard stop (`wants_stop`,
/// `Input::ConsumerLeft` via `deliver_stops`) and the soft stop
/// (`wants_stop_soon`, P4.10: `Input::StopSoon`, never a cancel).
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct SinkStops {
    /// The sink asked to stop the engine (`wants_stop` in `act`): not a
    /// client cancel - the cancel bit stays down so the `finish` tail still
    /// reaches the stream.
    pub(super) hard: bool,
    /// The sink asked for a soft stop (`wants_stop_soon`, P4.10).
    pub(super) soft: bool,
}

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
    /// The sink's two asks of the engine, grouped (the bool lint's threshold):
    /// the hard stop and the soft stop, both per pass.
    pub(super) stops: SinkStops,
    /// The request itself, cloned when it started: the words of a pass are made from it
    /// ([`pass_spec_of`]), as the Python's loop keeps its `prompt`/`cap`/`sampling` across passes.
    pub(super) request: GenRequest,
    /// The session's own prompt of the request (S round 1c): a text request's resolved
    /// [`SessionPrompt::Text`] with its clip, handed to every [`pass_spec_of`] of the request's
    /// passes; `None` for every other prompt, which keeps the reading of `request.input`.
    pub(super) own: Option<SessionPrompt>,
    /// The request's combined media embeddings file (`MV1b` slice 6): the `.sve`
    /// every pass's GENI/BGENI carries (Python's `self.embeddings.path`,
    /// basalt @ 0db0a4faa serve/service.py 225), unlinked when the request's
    /// side goes - [`Drop`] is Python's `run`'s `finally` unlink (service.py
    /// 1481-1485, 2306-2309) - and handed to every continuation pass's spec
    /// (the Python's loop keeps `embeddings` across passes, process.py 1456).
    pub(super) embeddings: Option<PathBuf>,
    /// What the passes that ended have cost (their figures are the one `Done`'s).
    pub(super) passes: PassTally,
    /// The counters the request's end adds (TM9), with the generation of the process
    /// the request was taken on: the end writes them only while the cell still
    /// belongs to that generation, Python's `if self.proc is proc` (process.py 525) -
    /// an ending that lands after a respawn adds nothing to the new process's figures.
    pub(super) tm9: Tm9Cell,
    /// The generation the request was taken on - the number its ending is guarded with.
    pub(super) generation: u64,
    /// TM9: the tokens the loop wrote - the deltas the producer took
    /// (`Producer::delta`'s `Ok`). This stops at the cancel or the leaving exactly as the
    /// reference's loop stops writing (`n` in the `finally`, `serve/service.py` 2306).
    pub(super) delivered: u32,
    /// TM9: the request's last DONE/BDONE - the reference's `engine.last` when it changed
    /// during this request (`serve/service.py` 2286-2288), `None` when no DONE arrived.
    pub(super) last_done: Option<crate::basalt::wire::Last>,
    /// TM9: the ending figures went in - [`note_ending`](Self::note_ending) is guarded by
    /// it, so overlapping endings (a death landing on a core whose request already ended)
    /// still add the figures exactly once per request.
    pub(super) ending: bool,
    /// The pass waiting for this pass's END (`LE1b` r1b, `LE1b` r1c F1): set when the sink's
    /// `next_pass` said `Some`, taken when the request moves to the next pass's core.
    pub(super) next: Option<SessionSpec>,
    /// `stamps["last_slot"]` from the pass that just ended (process_slots.py:408-412):
    /// taken from the core at its `End` and stamped into the next pass's spec, so its
    /// solo/admission pick can prefer the slot the request last ended in. `None` until
    /// a pass ends in a slot; a new request starts with none.
    pub(super) last_slot: Option<crate::basalt::session::SlotStamp>,
    /// C1a round 3b: the request PARKED at its pass end - the sink's [`PassStep::Wait`] answered
    /// because the rendered prompt's ids are not in its cell yet. `Some` is the parked state and
    /// carries the engine finish of the pass that parked, which [`TokenSink::resume_pass`]'s
    /// [`PassStep::End`] ends the reply with; `None` is not parked. A parked request keeps its
    /// place and its producer open - [`session_run_passes`](super::session_run_passes)'s
    /// `end_pass_or_drop` neither ends nor drops it - until the background encode's
    /// [`Event::Encoded`](super::session_run::Event::Encoded) resumes it, and a cancel or a
    /// leaving while parked ends it as a cancelled one does.
    ///
    /// An `Option` and not a `bool` for two reasons: the resume's `End` arm needs the finish the
    /// pass parked on, and a fourth `bool` field here is the `struct_excessive_bools` lint's
    /// threshold - the same reason `sent` is a struct of its own.
    pub(super) parked: Option<FinishReason>,
    /// The request's two one-shot events (TG1b-2), grouped: a struct holding more than three
    /// bools is the lint's own threshold, and neither flag may be an `#[allow]` away.
    pub(super) sent: RequestOnce,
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
    /// The finish to hand the sink for a pass that ended on the engine's `DONE`/`BDONE`.
    /// The engine's `cancel` word alone never decides a client cancel: in Python
    /// (`serve/service.py`) `drained = True` is set in the `for ... else:` of the token
    /// loop (L415-416, the generator ran to the engine's DONE, whatever its finish word),
    /// `finish` starts as `"length"` (L88) and is `"cancel"` only when `cancel.is_set()`
    /// (L569-570, the CLIENT's cancel event). A `Cancel` word after a DELIVERED soft stop
    /// (`STOP_SOON`) with no hard stop, no client cancel and no consumer leaving is that
    /// drained pass, so it reads as Python's default `Length` - the sink then wraps the
    /// thinking and runs the next pass instead of ending the reply as cancelled. Every
    /// other case keeps the engine's word.
    fn pass_engine_finish(&self, engine_finish: FinishReason) -> FinishReason {
        if engine_finish == FinishReason::Cancel
            && self.stops.soft
            && self.stop_delivered & STOP_SOON != 0
            && !self.stops.hard
            && !self.producer.cancelled()
            && !self.producer.state().consumer_left()
        {
            FinishReason::Length
        } else {
            engine_finish
        }
    }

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
    ///
    /// C1a round 3b: "the sink decides" is the sink's [`TokenSink::pass_step`] and not
    /// `next_pass`, so a rendered prompt whose ids are not encoded yet PARKS this request
    /// ([`parked`](Self::parked), [`PassStep::Wait`] of [`pass_end`](Self::pass_end)) instead of
    /// ending its reply, and a failed encode fails it with the tokenizer's text.
    pub(super) fn pass_done(&mut self, last: &crate::basalt::wire::Last, draining: bool) {
        let (engine_finish, usage, timings) = cost_of(last);
        // TM9: the request's last DONE - the reference's `engine.last` once this pass's line
        // arrived (`serve/service.py` 2286-2288 keeps it when the engine's `last` changed).
        self.last_done = Some(last.clone());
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
        self.pass_end(self.pass_engine_finish(engine_finish), draining);
    }

    /// The pass end's own answer (C1a round 3b run 2a): the sink's [`TokenSink::pass_step`]
    /// decides where `next_pass` could only continue or end, and the four answers are -
    ///
    /// - [`PassStep::Next`]: another GEN on the same sink and stream, its words built into
    ///   [`next`](Self::next) as today; an unbuildable spec is the request's error, ending it as
    ///   any other spec error does;
    /// - [`PassStep::End`]: today's end - [`end_reply`](Self::end_reply);
    /// - [`PassStep::Wait`]: the reply MAY continue but the rendered prompt's ids are not in the
    ///   session's cell yet, so the request PARKS - [`parked`](Self::parked) is set, neither
    ///   `finish` nor the producer's end is owed, and the loop carries on with the other cores;
    /// - [`PassStep::Fail`]: the prompt's encode failed, and the reply fails with its text.
    ///
    /// The producer's end is owed here and in `finish`: `finish_between_passes` ends it for the
    /// cancelled wait-end, and otherwise `finish` ends it exactly when no next pass is waiting
    /// (`next` is `None`) and the request is not parked, leaving it open when one is.
    fn pass_end(&mut self, engine_finish: FinishReason, draining: bool) {
        let step = self.sink.pass_step(engine_finish);
        self.answer(step, engine_finish, draining);
    }

    /// A parked request's pass end answered by the encode (C1a round 3b run 2a): the session's
    /// background encode filled the cell and sent the loop's `Event::Encoded`, so
    /// [`TokenSink::resume_pass`] runs the parked pass step again with the engine the pass parked
    /// on. The pass's figures were noted when it parked, so only the sink's answer is handled
    /// here - through the very [`answer`](Self::answer) the pass end's own answer goes through,
    /// and the caller reads [`parked`](Self::parked) and [`next`](Self::next) after it: a next
    /// pass to start, a reply ended (and failed, when the encode failed) to close, or a request
    /// parked once more.
    pub(super) fn resumed(&mut self, draining: bool) {
        let engine = self.parked.take().unwrap_or(FinishReason::Stop);
        let step = self.sink.resume_pass();
        self.answer(step, engine, draining);
    }

    /// The four answers of a pass step, the one way they are answered (C1a round 3b run 2a).
    fn answer(&mut self, step: PassStep, engine: FinishReason, draining: bool) {
        match step {
            PassStep::Next(words) => match pass_spec_of(&self.request, &words, self.own.as_ref()) {
                Err(error) => {
                    // TM9: the request's ending figures land before its error terminal -
                    // Python's `finally` adds them for this ending too (service.py 2282-2309).
                    self.note_ending(None);
                    self.producer.error(error);
                }
                Ok(mut spec) => {
                    // MV1b slice 6: a media request's continuation carries its
                    // embeddings file as pass 1 does (the Python's loop keeps
                    // `embeddings` across its passes, process.py 1456, 1721).
                    if let Some(path) = &self.embeddings {
                        spec.embeddings = Some(path.display().to_string());
                    }
                    self.next = Some(spec);
                }
            },
            PassStep::End => self.end_reply(engine, draining),
            PassStep::Wait => self.parked = Some(engine),
            PassStep::Fail(text) => self.fail_encode(text),
        }
    }

    /// The reply ends here (C1a round 3b): the sink's `finish` with the engine's finish, the ONE
    /// `Done` of the tallied figures - except a reply the client cancelled or hung up while the
    /// core still drains (`draining`, the release's "wait", `LE1b` r1c3 P1214-P1215/P1240), which
    /// ends as the cancelled one through [`finish_between_passes`](Self::finish_between_passes).
    fn end_reply(&mut self, engine_finish: FinishReason, draining: bool) {
        if draining && (self.producer.cancelled() || self.producer.state().consumer_left()) {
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
            // TM9: the request's ending figures - every ending adds them exactly once
            // (`note_ending`), this one through the sink's `Done`.
            self.note_ending(end.completion_tokens);
            // IR-1: the stop string that ended the reply rides on the Done (S2383).
            self.producer.delta(&end.delta).ok();
            let finish = self.reported(end.finish);
            self.producer
                .done_stopped(finish, usage, self.passes.timings(), end.stop_sequence);
        }
    }

    /// The prompt's encode failed (C1a round 3b run 2a): the cell holds `Err` and the request
    /// fails with the tokenizer's own text.
    ///
    /// `rust_differs`: Python lets the tokenizer's `KeyError`/`IndexError` from
    /// `PromptText.ids()` (basalt @ 0db0a4faa serve/prompt.py 45-53) escape `do_POST` -
    /// `handler.py` catches neither - so the server logs a traceback and the connection closes
    /// with no answer at all. Flowtilla answers 500 `server_error` with the tokenizer's text,
    /// which arrives as an error frame on an OPEN stream: the client is told what failed instead
    /// of watching a dead connection.
    fn fail_encode(&mut self, text: String) {
        // TM9: the request's ending figures land before its error terminal - Python's `finally`
        // adds them for this ending too (service.py 2282-2309).
        self.note_ending(None);
        self.producer.error(EngineError::Failed {
            status: Some(500),
            kind: "server_error".to_string(),
            message: text,
        });
    }

    /// A cancel or a leaving raised between two passes: no next pass starts (the Python's cancel
    /// `Event` is polled before the next `generate`, S2073) and the request ends as a cancelled
    /// one does today - the sink's `finish` with the engine's `Cancel`, its tail delta, the ONE
    /// `Done` of the tallied figures.
    pub(super) fn finish_between_passes(&mut self) {
        let end = self.sink.finish(FinishReason::Cancel);
        let usage = counted(self.passes.usage_at(end.reasoning_tokens), end.completion_tokens);
        // TM9: the cancelled ending adds its figures here - every caller of this method
        // (the draining `pass_done`, the `CancelledBetween` pass end, the silent-stop cancel,
        // the wait-end's cancel) ends the request through this one line.
        self.note_ending(end.completion_tokens);
        self.producer.delta(&end.delta).ok();
        let finish = self.reported(end.finish);
        self.producer
            .done_stopped(finish, usage, self.passes.timings(), end.stop_sequence);
        self.producer.end();
    }

    /// TM9: the request's ending figures, added EXACTLY ONCE for every ending of a request
    /// the engine took - the normal `Done`, the cancelled between-passes end, an engine
    /// error, the engine's death, a stalled stream: Python's `finally` adds them for every
    /// one of those endings (`serve/service.py` 2282-2309):
    ///
    /// - `prompt += prompt_tokens_seen(len(ids), last)` - the prompt the request got
    ///   through, `last` the request's last DONE or `{}` when no DONE arrived, with
    ///   `reused` REPLACED by `reused0` - the first pass's value, clamped by the
    ///   prompt's length (S2138-2140) - when the replacement holds (S2291-2292,
    ///   [`effective_last`](PassTally::effective_last));
    /// - `reused += last.reused or 0` - the cache hits of that DONE, the same replaced
    ///   figure;
    /// - `written += n` - the tokens the loop wrote: [`delivered`](Self::delivered), the
    ///   deltas the producer took, which stop at the cancel or the leaving exactly as the
    ///   reference's loop stops writing.
    ///
    /// The Rust counters keep the first two APART: the read (the server's own
    /// `read = prompt - reused`, `serve/service.py` 1280) goes to the prompt counter,
    /// the hits - CAPPED at the seen count, `rust_differs`, for the reason the site
    /// comment at [`Self::note_ending`]'s `note_figures` call gives - to the cache-hit
    /// counter, so `read + hits == seen` - Python's exposed `basalt_prompt_tokens_total`
    /// is the two summed (`serve/service.py` 2304-2305, `serve/prometheus.py` 189-195).
    /// The `ending` flag is what makes
    /// "exactly once" hold where the endings overlap: a death landing on a core whose
    /// request already ended adds nothing. The same guard drops the live REQUEST count by
    /// one - the count follows requests, not cores, so a request that moves to another core
    /// between passes is still one, and a drained core with no request is not running.
    pub(super) fn note_ending(&mut self, sink_n: Option<u32>) {
        if self.ending {
            return;
        }
        self.ending = true;
        // TM9 (Python's `if self.proc is proc`, `basalt @ 0db0a4faa serve/engine/process.py`
        // 525): the counters belong to the LIVE process. `metrics_for` answers THIS
        // generation's aggregator only while that process is still the live one; a respawn
        // swaps in a fresh aggregator, so an ending landing after it has no aggregator for
        // its generation and adds nothing to the new process's figures - it cannot reach
        // them. The `ending` flag is already set above: this request's ending is spent,
        // whoever's aggregator it lands on.
        let Some(metrics) = self.tm9.metrics_for(self.generation) else {
            return;
        };
        // Python's replacement (S2291-2292): the ending reads the last DONE with
        // `reused` REPLACED by `reused0` - the first pass's value - so a multi-pass
        // request's figures are the reference's for the same script.
        let last = self.passes.effective_last(self.last_done.as_ref());
        let seen = prompt_tokens_seen(self.ending_prompt_len(), last.as_ref());
        let reused = u32::try_from(last.as_ref().and_then(|last| last.reused).unwrap_or(0).max(0)).unwrap_or(u32::MAX);
        let generated = sink_n.unwrap_or(self.delivered);
        // The hits never exceed `seen`, and `rust_differs` says why the cap is needed at
        // all (TM9 round 6, L9). Python's own `reused` total is UNCAPPED
        // (`("reused", last.get("reused") or 0)`, `basalt @ 0db0a4faa serve/service.py`
        // 2305): it never over-reports only because the reference clamps the booked
        // `reused0` by the REQUEST's `len(ids)` (2138-2140) - while Rust's tally clamps it
        // by the FIRST DONE's own `prompt_tokens` (see `PassTally::note`), a number the
        // engine writes. An engine that reports more `reused` than the prompt it read (the
        // `over_reuse_engine.sh` stub: 50 hits on a 3-token prompt, `prompt_tokens` 60)
        // therefore hands Rust a raw `reused` above `seen`, where Python's is the prompt.
        // Capping the hits at `seen` is what keeps the documented reconstruction rule true
        // - `read + hits == seen ==` Python's `totals["prompt"]` (`Metrics`:
        // `prompt_tokens_total` + `prefix_cache_hit_tokens_total` is the reference's prompt
        // total, `serve/service.py` 2304-2305, `serve/prometheus.py` 189-195) - and keeps
        // `read` from saturating at 0 next to hits the request never had. The golden
        // `ending_over_reuse_capped` and `basalt_tm9_hits_are_capped_at_the_prompt_seen`
        // pin both sides of it.
        metrics.note_figures(
            u64::from(seen.saturating_sub(reused)),
            u64::from(reused.min(seen)),
            u64::from(generated),
        );
        // TM9: the live REQUEST count goes down here - exactly once per request, at its
        // ending - so the count follows requests, not cores (a moved request is still one,
        // a drained core with no request is not running). The `ending` guard above is what
        // makes an end without a start impossible.
        metrics.request_ended();
    }

    /// The prompt length the ending's `seen` counts from: the request's own ids (the engine
    /// read them); for a text prompt the engine tokenizes, the engine's own count from the
    /// DONEs it sent - 0 before any, a documented divergence (the request side never learns
    /// the encoded length of a text prompt without a DONE, where Python's `len(ids)` is the
    /// service's own encoding); `Messages` never reaches a core (`session_map.rs` 95).
    fn ending_prompt_len(&self) -> u32 {
        match &self.request.input {
            Prompt::Tokens(ids) => u32::try_from(ids.len()).unwrap_or(u32::MAX),
            Prompt::Text(_) => self.passes.usage_at(0).prompt_tokens,
            Prompt::Messages(_) => 0,
        }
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
        if self.stops.hard && self.producer.cancelled() {
            FinishReason::Cancel
        } else {
            sink
        }
    }
}

/// The backstop (TM9 round 3 item 6): every start has an end. A request side dropped while
/// its ending is unrecorded would leak the request's figures and its place in the live
/// count - the `debug_assert` fails the tests (and every debug build) at the offending
/// drop; a release build pays nothing. The test
/// `a_request_side_dropped_without_its_ending_fails_the_backstop` (below) IS the drop that
/// skips the ending.
impl Drop for RequestSide {
    fn drop(&mut self) {
        // Silent while the thread is already unwinding: a second panic inside a
        // destructor aborts the process (SIGABRT) and would mask the first failure -
        // the P20 plant run showed exactly that (the admission test asserted first,
        // then this assert, then the abort). The backstop is for the clean run: a
        // live request dropped without its ending recorded fails the test right there.
        debug_assert!(
            self.ending || std::thread::panicking(),
            "a live request was dropped without its ending recorded"
        );
        // MV1b slice 6: Python's `run` unlinks the request's combined embeddings
        // file in its `finally` (basalt @ 0db0a4faa serve/service.py 2306-2309;
        // `prepare`'s own unlink covers a failure before the run, 1481-1485).
        // The request side's lifetime IS the request's, so its end is the unlink.
        if let Some(path) = self.embeddings.take() {
            crate::basalt::vision::workdir::unlink_quietly(&path);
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

    /// Whether `reused0` replaces the figures of the LAST NOTED pass - the Done event's own
    /// `cached`/`prompt_ms` (S2291-2294): both callers run only where that pass's DONE ended
    /// the request, so there it IS the final line. The ENDING's replacement reads the final
    /// line's own `reused` instead ([`effective_last`](Self::effective_last)).
    fn replaced(&self) -> bool {
        self.reused0.is_some() && self.last_reused.is_some()
    }

    /// The `last` the ENDING's figures read (the restart note's item 7;
    /// `basalt @ 0db0a4faa serve/service.py` 2291-2292): the request's last DONE as
    /// the engine wrote it, with `reused` REPLACED by `reused0` - the first pass's
    /// value, clamped by the prompt's length (S2138-2140) - when the replacement
    /// holds: S2291's guard reads THIS line's own `reused`, not the last noted pass's,
    /// because the final DONE of an error ending never reaches `note` (the engine-error
    /// arm of `session_run_passes`) and the tally's `last_reused` would be stale.
    /// `prompt_tokens_seen`' cancel clamp and the totals' `reused` both read
    /// the replaced figure, so a multi-pass request's prompt figure is the
    /// reference's for the same script. `prompt_ms`' replacement (S2293-2294)
    /// touches no figure the counters read, so it is not ported here.
    pub(super) fn effective_last(&self, last: Option<&crate::basalt::wire::Last>) -> Option<crate::basalt::wire::Last> {
        let mut last = last.cloned()?;
        if self.reused0.is_some() && last.reused.is_some() {
            if let Some(reused0) = self.reused0 {
                last.reused = Some(i64::from(reused0));
            }
        }
        Some(last)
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

/// What happens exactly once per request, however many passes it runs (TG1b-2): the two events
/// it owes and its first token. None is ever reset at a pass boundary: they move whole to the
/// next pass's core. (Grouped apart from `RequestSide`, whose bools would pass clippy's
/// `struct_excessive_bools` with them.)
#[derive(Debug, Default)]
pub(super) struct RequestOnce {
    /// Whether this request's `Counted` went out (`act`'s Counted arm): ONCE per REQUEST, so a
    /// second pass's `PT` never sends another - the producer's own refusal is not what holds it
    /// (Python's `tokens_known(prompt)`, `basalt @ 0db0a4faa serve/service.py` 1630).
    pub(super) counted_sent: bool,
    /// Whether a Delta that carried a token went out: the FIRST non-empty Delta takes the
    /// request's `prompt_ms` and `reused` (Python's `_note`, `serve/service.py` 1637-1645).
    pub(super) first_sent: bool,
    /// Whether this request got its first token, empty Delta or not: Python calls `_note` for
    /// EVERY token (`basalt @ 0db0a4faa serve/service.py` 2022, 2234) and `_note` freezes
    /// `first_token`, `prompt_ms` and `reused` at the first one (1637-1645), even while a
    /// buffering shaper holds the text back. From here on the read figures stop moving; the
    /// first token-carrying Delta still carries them.
    pub(super) token_seen: bool,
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
    use super::{Bound, PassTally, RequestSide, SinkStops};
    use crate::basalt::backend::session_task::ByteSink;
    use crate::basalt::metrics_agg::new_cell;
    use crate::generate::{channel, GenRequest, Timings, Usage};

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

    /// Round 3 item 7 (basalt @ 0db0a4faa serve/service.py 2291): the ending's replacement
    /// reads the FINAL DONE's own `reused` - an error DONE that never reached `note` (the
    /// engine-error arm of `session_run_passes`) leaves the tally's `last_reused` at the
    /// previous pass's value, and the final line here carries no `reused` field at all, so
    /// nothing is replaced and the totals book 0 (S2305 `last.get("reused") or 0`).
    #[test]
    fn the_replacement_reads_the_final_dones_own_reused() {
        let mut tally = PassTally::default();
        // The first pass ended with a DONE reporting `reused=2`: the tally's `reused0`.
        tally.note(
            &usage(10, 2, 0),
            &Timings {
                prompt_ms: 5.0,
                generate_ms: 20.0,
            },
            Some(2),
            Some(5.0),
        );
        // The final DONE says `error` and carries no `reused` field (the line stops before
        // process.py 756's nine): the engine-error arm notes no pass with it.
        let final_done = crate::basalt::wire::Last {
            finish: Some("error".to_string()),
            ..Default::default()
        };
        assert_eq!(
            tally.effective_last(Some(&final_done)).and_then(|last| last.reused),
            None,
            "S2291 checks the FINAL DONE's own `reused`: a field the final line never carried is not replaced in"
        );
        // The multi-pass replacement still holds when the final line carries its own.
        let with_reused = crate::basalt::wire::Last {
            finish: Some("cancel".to_string()),
            reused: Some(7),
            ..Default::default()
        };
        assert_eq!(
            tally.effective_last(Some(&with_reused)).and_then(|last| last.reused),
            Some(2),
            "the first pass's `reused0` replaces the final line's own when it carries one"
        );
    }

    /// Round 3 item 6's backstop: `RequestSide`'s `Drop` fails a debug build when a request
    /// side is dropped while its ending is unrecorded - every start has an end. This test IS
    /// the drop that skips the ending: the backstop's own proof that it bites. Remove the
    /// `Drop` impl and this test fails without panicking (the `#[should_panic]` unmet).
    #[should_panic(expected = "a live request was dropped without its ending recorded")]
    #[test]
    fn a_request_side_dropped_without_its_ending_fails_the_backstop() {
        let (_stream, producer) = channel();
        let req = RequestSide {
            sink: Box::new(ByteSink::new()),
            producer,
            stop_delivered: 0,
            bound: Bound::Over,
            stalled: false,
            stops: SinkStops::default(),
            request: GenRequest::text(String::new(), 5),
            own: None,
            embeddings: None,
            passes: PassTally::default(),
            tm9: new_cell(),
            generation: 0,
            delivered: 0,
            last_done: None,
            ending: false,
            next: None,
            last_slot: None,
            parked: None,
            sent: super::RequestOnce::default(),
            counted_n: None,
            read_ms: None,
            reused_raw: None,
            prefill_done: None,
            pass_tokens: 0,
            win_done: (0, 0),
            win_run: (0, 0),
        };
        drop(req);
    }
}
